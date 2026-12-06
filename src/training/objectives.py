from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.dataset.token_stream import (
    CLS,
    EMPTY,
    N_SLOTS,
    PAD,
    SEP,
    SEGMENT_LEN,
    TURN_WHITE,
)
from src.modeling.autoencoder.model import restoration_targets
from src.modeling.masking import IGNORE_INDEX
from src.training.aux_heads import auxiliary_head_losses, segment_global_targets
from src.training.contrastive import build_contrastive_masks, supcon_loss
from src.training.motif_loss import (
    MotifLossConfig,
    fully_visible_positions,
    metadata_loss,
    motif_loss,
    short_window_mask,
)

_WEIGHT_NAMES = (
    "mlm_weight",
    "visible_identity_weight",
    "inv_weight",
    "var_weight",
    "cov_weight",
    "nce_weight",
    "alone_var_weight",
    "alone_cov_weight",
    "material_weight",
    "piece_count_weight",
    "phase_weight",
    "turn_weight",
    "castle_weight",
    "ep_weight",
)


@dataclass(frozen=True)
class AuxiliaryLossConfig:
    """Weights for MLM plus optional geometry and contrastive terms.

    Setting ``nce_weight`` to zero removes the InfoNCE term entirely, so the
    same training entry point can run the MLM-only baseline. The defaults come
    from the tiny objective sweep (2026-10-25): strong VICReg variance plus a
    context-removal invariance term and a small InfoNCE weight.
    """

    mlm_weight: float = 1.0
    visible_identity_weight: float = 0.0
    inv_weight: float = 0.5
    var_weight: float = 1.0
    cov_weight: float = 0.1
    nce_weight: float = 0.1
    nce_temperature: float = 0.1
    alone_var_weight: float = 1.0
    alone_cov_weight: float = 0.1
    alone_targets_per_window: int = 4
    min_visible_content: int = 16
    vicreg_gamma: float = 1.0
    vicreg_eps: float = 1e-4
    warmup_steps: int = 200
    content_pooling: bool = True
    use_supcon: bool = False
    temporal_radius: int = 3
    opening_ply_threshold: int = 30
    material_weight: float = 0.0
    piece_count_weight: float = 0.0
    phase_weight: float = 0.0
    turn_weight: float = 0.0
    castle_weight: float = 0.0
    ep_weight: float = 0.0
    motif: MotifLossConfig | None = None

    def __post_init__(self):
        for name in _WEIGHT_NAMES:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.nce_temperature <= 0:
            raise ValueError("nce_temperature must be positive")
        if self.vicreg_gamma <= 0:
            raise ValueError("vicreg_gamma must be positive")
        if self.vicreg_eps <= 0:
            raise ValueError("vicreg_eps must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.alone_targets_per_window < 1:
            raise ValueError("alone_targets_per_window must be at least 1")
        if not 0 <= self.min_visible_content <= N_SLOTS:
            raise ValueError("min_visible_content must be between 0 and N_SLOTS")
        if self.temporal_radius < 0:
            raise ValueError("temporal_radius must be non-negative")
        if self.opening_ply_threshold < 0:
            raise ValueError("opening_ply_threshold must be non-negative")
        return

    def auxiliary_enabled(self) -> bool:
        if self.motif is not None:
            return True
        return any(
            weight > 0
            for weight in (
                self.visible_identity_weight,
                self.inv_weight,
                self.var_weight,
                self.cov_weight,
                self.nce_weight,
                self.alone_var_weight,
                self.alone_cov_weight,
                self.material_weight,
                self.piece_count_weight,
                self.phase_weight,
                self.turn_weight,
                self.castle_weight,
                self.ep_weight,
            )
        )

    def auxiliary_scale(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, max(0.0, step / self.warmup_steps))

    def heads_enabled(self) -> bool:
        return any(
            weight > 0
            for weight in (
                self.material_weight,
                self.piece_count_weight,
                self.phase_weight,
                self.turn_weight,
                self.castle_weight,
                self.ep_weight,
            )
        )

    def head_weights(self) -> dict[str, float]:
        return {
            "material": self.material_weight,
            "piece_count": self.piece_count_weight,
            "phase": self.phase_weight,
            "turn": self.turn_weight,
            "castle": self.castle_weight,
            "ep": self.ep_weight,
        }


def vicreg_terms(
    embeddings: torch.Tensor,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg variance hinge and off-diagonal covariance penalty."""
    z = embeddings.float()
    z = z - z.mean(dim=0, keepdim=True)
    count = max(1, z.shape[0] - 1)
    variance = (z * z).sum(dim=0) / count
    variance_loss = torch.clamp(gamma - torch.sqrt(variance + eps), min=0).mean()
    covariance = (z.T @ z) / count
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = (off_diagonal**2).sum() / covariance.shape[0]
    return variance_loss, covariance_loss


def alignment_loss(anchors: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Mean cosine distance between context-removal views."""
    similarity = F.cosine_similarity(
        anchors.float(), positives.float(), dim=-1, eps=1e-8
    )
    return (1.0 - similarity).mean()


def visible_content_identity_loss(
    hidden: torch.Tensor,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    padding_mask: torch.Tensor,
    head: torch.nn.Module,
) -> torch.Tensor:
    """Predict each visible content token from its own isolated hidden state.

    Masked positions, state tokens, CLS/SEP, and padding are ignored. This is
    the per-token supervision missing from the pooled retrieval path in the
    practical alternative.
    """
    visible = (
        padding_mask.bool()
        & (tokens >= EMPTY)
        & (tokens < TURN_WHITE)
        & targets.eq(IGNORE_INDEX)
    )
    if not visible.any():
        return hidden.new_zeros(())
    logits = head(hidden[visible])
    return F.cross_entropy(logits, tokens[visible])


def info_nce_loss(
    anchors: torch.Tensor,
    positives: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """In-batch InfoNCE with the matching pair on the diagonal."""
    anchors = F.normalize(anchors.float(), dim=-1)
    positives = F.normalize(positives.float(), dim=-1)
    logits = anchors @ positives.T / temperature
    labels = torch.arange(anchors.shape[0], device=anchors.device)
    return F.cross_entropy(logits, labels)


def auxiliary_losses(
    mlm_loss: torch.Tensor,
    embeddings: torch.Tensor | None,
    window_targets: torch.Tensor | None,
    alone_targets: torch.Tensor | None,
    config: AuxiliaryLossConfig,
    step: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine MLM with the enabled geometry terms.

    ``components`` contains unweighted losses keyed by name; ``total`` applies
    the configured weights and the optional auxiliary warmup.
    """
    components = {"mlm": mlm_loss}
    total = config.mlm_weight * mlm_loss
    scale = config.auxiliary_scale(step)

    if config.var_weight > 0 or config.cov_weight > 0:
        if embeddings is None:
            raise ValueError("embeddings are required for variance/covariance")
        var_loss, cov_loss = vicreg_terms(
            embeddings, gamma=config.vicreg_gamma, eps=config.vicreg_eps
        )
        if config.var_weight > 0:
            components["var"] = var_loss
            total = total + config.var_weight * scale * var_loss
        if config.cov_weight > 0:
            components["cov"] = cov_loss
            total = total + config.cov_weight * scale * cov_loss

    if config.alone_var_weight > 0 or config.alone_cov_weight > 0:
        if alone_targets is None:
            raise ValueError(
                "alone embeddings are required for alone variance/covariance"
            )
        alone_var_loss, alone_cov_loss = vicreg_terms(
            alone_targets, gamma=config.vicreg_gamma, eps=config.vicreg_eps
        )
        if config.alone_var_weight > 0:
            components["alone_var"] = alone_var_loss
            total = total + config.alone_var_weight * scale * alone_var_loss
        if config.alone_cov_weight > 0:
            components["alone_cov"] = alone_cov_loss
            total = total + config.alone_cov_weight * scale * alone_cov_loss

    if config.inv_weight > 0:
        if window_targets is None or alone_targets is None:
            raise ValueError("paired embeddings are required for invariance")
        inv_loss = alignment_loss(window_targets, alone_targets)
        components["inv"] = inv_loss
        total = total + config.inv_weight * scale * inv_loss

    if config.nce_weight > 0 and not config.use_supcon:
        if window_targets is None or alone_targets is None:
            raise ValueError("paired embeddings are required for InfoNCE")
        nce_loss = info_nce_loss(
            window_targets, alone_targets, temperature=config.nce_temperature
        )
        components["nce"] = nce_loss
        total = total + config.nce_weight * scale * nce_loss

    return total, components


def select_target_segments(
    segment_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pick one valid segment per window for the context-removal view."""
    weights = segment_mask.to(torch.float32)
    empty = weights.sum(dim=1) <= 0
    if empty.any():
        weights = weights.clone()
        weights[empty, 0] = 1.0
    return torch.multinomial(weights, 1, generator=generator).squeeze(1)


def visible_content_segment_mask(
    tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    targets: torch.Tensor,
    n_segments: int,
    min_content: int,
) -> torch.Tensor:
    """Return segments whose content is visible enough to form a valid pair.

    A content token is visible only when it was not selected as an MLM target.
    Segments below ``min_content`` visible squares are unrecoverable under
    content isolation and must not be used as contrastive targets.
    """
    if min_content < 0:
        raise ValueError("min_content must be non-negative")
    valid = (
        padding_mask.bool()
        & (tokens >= EMPTY)
        & (tokens < TURN_WHITE)
        & targets.eq(IGNORE_INDEX)
    )
    valid = valid & segment_ids.lt(n_segments)
    counts = torch.zeros(
        (tokens.shape[0], n_segments),
        device=tokens.device,
        dtype=torch.float32,
    )
    index = segment_ids.clamp(0, n_segments - 1)
    counts.scatter_add_(1, index, valid.to(counts.dtype))
    return counts >= min_content


def select_target_segments_multi(
    segment_mask: torch.Tensor,
    count: int,
    generator: torch.Generator | None = None,
    start_index: torch.Tensor | None = None,
    opening_ply_threshold: int = 0,
) -> list[list[int]]:
    """Pick up to ``count`` distinct non-opening segments per window.

    Returning several targets per window increases the effective number of
    InfoNCE negatives and makes the other targets from the same window hard
    negatives for each other. When ``opening_ply_threshold`` is positive,
    a segment is eligible only if ``start_index + segment_index`` reaches
    the threshold. A row with no eligible segment yields an empty list.
    """
    if opening_ply_threshold < 0:
        raise ValueError("opening_ply_threshold must be non-negative")
    eligible = segment_mask.bool()
    if opening_ply_threshold > 0:
        if start_index is None:
            start_index = torch.zeros(
                segment_mask.shape[0],
                dtype=torch.long,
                device=segment_mask.device,
            )
        if start_index.shape != (segment_mask.shape[0],):
            raise ValueError("start_index must match segment_mask rows")
        positions = torch.arange(segment_mask.shape[1], device=segment_mask.device)
        plies = start_index.to(segment_mask.device)[:, None] + positions[None, :]
        eligible = eligible & (plies >= opening_ply_threshold)
    scores = torch.rand(
        segment_mask.shape, generator=generator, device=segment_mask.device
    ).masked_fill(~eligible, float("-inf"))
    order = torch.argsort(scores, dim=1, descending=True)
    counts = eligible.sum(dim=1).clamp_max(count)
    order_cpu = order.cpu()
    counts_cpu = counts.cpu().tolist()
    selected: list[list[int]] = []
    for row, take in enumerate(counts_cpu):
        selected.append(order_cpu[row, :take].tolist() if take > 0 else [])
    return selected


def select_clustered_target_segments(
    segment_mask: torch.Tensor,
    start_index: torch.Tensor,
    count: int,
    temporal_radius: int,
    opening_ply_threshold: int = 0,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """Pick temporally clustered SupCon target segments per window.

    Each row returns up to ``count`` distinct segment indices. Segments whose
    global ply (``start_index + segment index``) is below
    ``opening_ply_threshold`` are never eligible, so a window that lies fully
    inside the opening yields no targets. Targets are grouped around random
    anchors so every member of a group has a neighbour within
    ``temporal_radius``; unpaired leftovers only fill the remaining quota when
    the window does not contain enough clusterable segments.
    """
    if segment_mask.ndim != 2:
        raise ValueError("segment_mask must be two-dimensional")
    if start_index.shape != (segment_mask.shape[0],):
        raise ValueError("start_index must match segment_mask rows")
    if count < 0:
        raise ValueError("count must be non-negative")
    if temporal_radius < 0:
        raise ValueError("temporal_radius must be non-negative")
    if opening_ply_threshold < 0:
        raise ValueError("opening_ply_threshold must be non-negative")
    if count == 0:
        return [[] for _ in range(segment_mask.shape[0])]

    device = segment_mask.device
    positions = torch.arange(segment_mask.shape[1], device=device)
    plies = start_index.to(device)[:, None] + positions[None, :]
    eligible = segment_mask.bool() & (plies >= opening_ply_threshold)
    scores = torch.rand(segment_mask.shape, generator=generator, device=device)
    scores = scores.masked_fill(~eligible, float("-inf"))
    order = torch.argsort(scores, dim=1, descending=True).cpu()
    eligible_cpu = eligible.cpu()

    cluster_size = 2 * temporal_radius + 1
    n_clusters = max(1, (count + cluster_size - 1) // cluster_size)
    per_cluster = max(1, (count + n_clusters - 1) // n_clusters)

    selected: list[list[int]] = []
    for row in range(segment_mask.shape[0]):
        order_row = [
            int(index)
            for index in order[row].tolist()
            if bool(eligible_cpu[row, index])
        ]
        chosen: list[int] = []
        chosen_set: set[int] = set()
        for anchor in order_row:
            if len(chosen) >= count:
                break
            if anchor in chosen_set:
                continue
            neighbours = [
                index
                for index in order_row
                if index not in chosen_set
                and index != anchor
                and abs(index - anchor) <= temporal_radius
            ]
            if not neighbours:
                continue
            cluster = [anchor, *neighbours[: per_cluster - 1]]
            chosen_set.update(cluster)
            chosen.extend(cluster)
        for anchor in order_row:
            if len(chosen) >= count:
                break
            if anchor in chosen_set:
                continue
            chosen_set.add(anchor)
            chosen.append(anchor)
        selected.append(sorted(chosen[:count]))
    return selected


def restore_visible_tokens(tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Replace masked tokens with their original targets.

    The training window is masked, but the retrieval/evaluation view is fully
    visible. The alone view used by invariance, InfoNCE and alone VICReg must
    therefore be reconstructed without mask tokens.
    """
    visible = tokens.clone()
    mask = targets.ne(IGNORE_INDEX)
    visible[mask] = targets[mask]
    return visible


def extract_alone_views_multi(
    tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    targets_per_row: list[list[int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one-segment packs for multiple target positions per window.

    Returns the packed views plus the window row and target segment id for
    each view, so the caller can gather the matching in-context embeddings.
    """
    view_rows: list[int] = []
    view_targets: list[int] = []
    for row, target_ids in enumerate(targets_per_row):
        for target in target_ids:
            view_rows.append(row)
            view_targets.append(int(target))

    device = tokens.device
    rows = torch.tensor(view_rows, dtype=torch.long, device=device)
    targets = torch.tensor(view_targets, dtype=torch.long, device=device)
    if rows.numel() == 0:
        empty = torch.empty((0, 0), dtype=tokens.dtype, device=device)
        empty_long = torch.empty((0, 0), dtype=torch.long, device=device)
        empty_bool = torch.empty((0, 0), dtype=torch.bool, device=device)
        return empty, empty_long, empty_bool, rows, targets

    row_tokens = tokens[rows]
    row_segments = segment_ids[rows]
    board = (
        padding_mask[rows]
        & row_tokens.ne(CLS)
        & row_tokens.ne(SEP)
        & row_segments.eq(targets.unsqueeze(1))
    )
    lengths = board.sum(dim=1)
    max_len = int(lengths.max().item())
    total_len = max_len + 2
    alone_tokens = torch.full(
        (len(rows), total_len), PAD, dtype=tokens.dtype, device=device
    )
    alone_tokens[:, 0] = CLS
    rank = torch.cumsum(board.long(), dim=1) - 1
    view_index, position_index = board.nonzero(as_tuple=True)
    alone_tokens[view_index, 1 + rank[view_index, position_index]] = row_tokens[
        view_index, position_index
    ]
    view_index = torch.arange(len(rows), device=device)
    alone_tokens[view_index, 1 + lengths] = SEP
    alone_segments = torch.zeros(
        (len(rows), total_len), dtype=torch.long, device=device
    )
    alone_segments[view_index, 1 + lengths] = 1
    alone_padding = torch.arange(total_len, device=device).unsqueeze(0) <= (
        lengths + 1
    ).unsqueeze(1)
    return alone_tokens, alone_segments, alone_padding, rows, targets


def extract_alone_views(
    tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one-segment packs for the target positions, without context."""
    targets_per_row = [[int(target)] for target in target_ids.tolist()]
    alone_tokens, alone_segments, alone_padding, _, _ = extract_alone_views_multi(
        tokens, segment_ids, padding_mask, targets_per_row
    )
    return alone_tokens, alone_segments, alone_padding


def unwrap_model(model):
    """Strip torch.compile/DDP wrappers to reach the underlying module."""
    while True:
        inner = getattr(model, "module", None)
        if inner is None:
            inner = getattr(model, "_orig_mod", None)
        if inner is None or inner is model:
            return model
        model = inner


@dataclass(frozen=True)
class TrainingLossParts:
    """The weighted objective split into its reconstruction and auxiliary terms.

    ``total`` is what is differentiated during training. ``reconstruction`` and
    ``auxiliary`` are the two terms as they enter that total, so their
    gradients add up to the total gradient. ``auxiliary`` is ``None`` when the
    objective is pure reconstruction.
    """

    total: torch.Tensor
    reconstruction: torch.Tensor | None
    auxiliary: torch.Tensor | None
    components: dict[str, torch.Tensor]


def _motif_loss_parts(
    encoder,
    output: dict,
    batch: dict[str, torch.Tensor],
    config: AuxiliaryLossConfig,
    step: int,
) -> TrainingLossParts:
    """Motif + metadata objective with a clean short-window view.

    Long windows keep the masked-pass readout on fully visible positions. Short
    windows contribute a second, clean encoder pass so every position in that
    window is identifiable while reconstruction remains masked.
    """
    motif_config = config.motif
    if motif_config is None:
        raise ValueError("motif configuration is required")
    if encoder.motif is None:
        raise ValueError("model was built without a motif head")
    alpha = motif_config.alpha_at(step)
    if alpha == 0.0:
        recon_loss = config.mlm_weight * output["loss"]
        return TrainingLossParts(
            total=recon_loss,
            reconstruction=recon_loss,
            auxiliary=None,
            components={
                "mlm": recon_loss.detach(),
                "alpha": recon_loss.new_tensor(0.0),
                "recon_scaled": recon_loss.detach(),
            },
        )
    if "motif_targets" not in batch or "motif_mask" not in batch:
        raise ValueError(
            "the motif objective requires feature targets; enable feature reading "
            "for the optimized dataset"
        )

    tokens = batch["tokens"]
    targets = batch["targets"]
    segment_ids = batch["segment_ids"]
    padding_mask = batch["padding_mask"]
    motif_targets = batch["motif_targets"]
    motif_mask = batch["motif_mask"]
    layout = encoder.motif.layout
    masked_latent = output["latent"]

    short = short_window_mask(segment_ids, motif_config.min_segments)
    visible = fully_visible_positions(
        tokens,
        targets,
        segment_ids,
        padding_mask,
        SEGMENT_LEN,
    )
    long_visible = visible & ~short.unsqueeze(1)
    position_mode = getattr(encoder.config, "motif_input", "latent") == "position"
    masked_features = output.get("position_hidden") if position_mode else masked_latent
    if masked_features is None:
        raise ValueError("position motif mode requires pooled encoder features")
    masked_predictions = encoder.predict_motifs(masked_features, segment_ids)
    masked_slots = masked_predictions.logits.shape[1]
    result = motif_loss(
        masked_predictions,
        motif_targets[:, :masked_slots],
        motif_mask[:, :masked_slots],
        layout,
        visible=long_visible,
        config=motif_config,
    )

    if motif_config.short_clean and encoder.training and bool(short.any()):
        gold = restoration_targets(tokens[short], targets[short])
        if position_mode:
            clean_features = encoder.encode_positions(
                gold,
                segment_ids[short],
                padding_mask[short],
            )
        else:
            clean_features = encoder.encode_latent(
                gold,
                segment_ids[short],
                padding_mask[short],
            )
        clean_predictions = encoder.predict_motifs(
            clean_features,
            segment_ids[short],
        )
        # The short subset can have fewer positions than the batch-wide target
        # width, so align both to the readout's slot count.
        clean_slots = clean_predictions.logits.shape[1]
        clean_result = motif_loss(
            clean_predictions,
            motif_targets[short][:, :clean_slots],
            motif_mask[short][:, :clean_slots],
            layout,
            config=motif_config,
        )
        result = result.combine(clean_result)

    metadata_output = encoder.predict_metadata(masked_latent)
    metadata_targets = batch.get("metadata_targets")
    if not isinstance(metadata_targets, dict):
        metadata_targets = {}
    meta = metadata_loss(
        metadata_output["result"],
        metadata_output["elo"],
        metadata_output["plies"],
        metadata_targets,
        batch.get("start_index"),
        motif_config,
    )

    aux = (
        motif_config.motif_weight * result.loss
        + motif_config.metadata_weight * meta.loss
    )
    recon_loss = config.mlm_weight * output["loss"]
    recon_term = (1.0 - alpha) * recon_loss / motif_config.recon_scale
    aux_term = alpha * aux / motif_config.aux_scale
    total = recon_term + aux_term

    components: dict[str, torch.Tensor] = {
        "mlm": recon_loss.detach(),
        "motif": result.loss.detach(),
        "meta": meta.loss.detach(),
        "aux": aux.detach(),
        "alpha": recon_loss.new_tensor(alpha),
        "recon_scaled": recon_term.detach(),
        "aux_scaled": aux_term.detach(),
    }
    for key, value in result.components.items():
        components[f"motif_{key}"] = value.detach()
    for key, value in meta.components.items():
        components[f"meta_{key}"] = value.detach()
    return TrainingLossParts(
        total=total,
        reconstruction=recon_term,
        auxiliary=aux_term,
        components=components,
    )


def compute_training_loss_parts(
    model,
    batch: dict[str, torch.Tensor],
    config: AuxiliaryLossConfig,
    step: int = 0,
    generator: torch.Generator | None = None,
    encode_views_fn=None,
    encode_views_alone_fn=None,
    content_hidden_fn=None,
) -> TrainingLossParts:
    """Run the model and return the weighted objective split into terms."""
    tokens = batch["tokens"]
    segment_ids = batch["segment_ids"]
    padding_mask = batch["padding_mask"]
    output = model(
        tokens,
        segment_ids,
        padding_mask=padding_mask,
        targets=batch["targets"],
        weights=batch["weights"],
    )
    mlm_loss = output["loss"]
    if config.motif is not None:
        return _motif_loss_parts(unwrap_model(model), output, batch, config, step)
    if not config.auxiliary_enabled():
        return TrainingLossParts(
            total=mlm_loss,
            reconstruction=mlm_loss,
            auxiliary=None,
            components={"mlm": mlm_loss.detach()},
        )

    encoder = unwrap_model(model)
    scale = config.auxiliary_scale(step)
    visible_identity = None
    content_hidden = None
    if config.visible_identity_weight > 0:
        if content_hidden_fn is not None:
            content_hidden = content_hidden_fn(tokens, segment_ids, padding_mask)
        else:
            content_hidden = encoder.content_hidden_states(
                tokens, segment_ids, padding_mask
            )
        visible_identity = visible_content_identity_loss(
            content_hidden,
            tokens,
            batch["targets"],
            padding_mask,
            encoder.head,
        )
    encode_views = encode_views_fn or encoder.encode_views
    if encode_views_alone_fn is not None:
        encode_views_alone = encode_views_alone_fn
    else:
        encode_views_alone = getattr(encoder, "encode_views_alone", encode_views)
    if config.content_pooling or config.use_supcon:
        views = output.get("views")
        if content_hidden is not None:
            pooled, segment_mask = encoder.pool_content(
                content_hidden, tokens, segment_ids, padding_mask
            )
        elif views is not None:
            pooled, _, segment_mask = views
        else:
            pooled, _, segment_mask = encode_views(tokens, segment_ids, padding_mask)
    elif content_hidden is not None:
        pooled, segment_mask = encoder.pool_hidden(
            content_hidden, tokens, segment_ids, padding_mask
        )
    else:
        pooled, segment_mask = encoder.pool_hidden(
            output["hidden_states"], tokens, segment_ids, padding_mask
        )
    embeddings = (
        pooled[segment_mask]
        if (config.var_weight > 0 or config.cov_weight > 0)
        else None
    )

    needs_state = any(
        weight > 0
        for weight in (config.turn_weight, config.castle_weight, config.ep_weight)
    )
    needs_alone = (
        config.inv_weight > 0
        or config.nce_weight > 0
        or config.alone_var_weight > 0
        or config.alone_cov_weight > 0
        or config.heads_enabled()
    )
    window_targets = None
    alone_targets = None
    alone_state = None
    alone_tokens = None
    alone_segments = None
    alone_padding = None
    view_rows = None
    view_targets = None
    if needs_alone:
        visible_tokens = restore_visible_tokens(tokens, batch["targets"])
        raw_start_index = batch.get("start_index")
        start_index = raw_start_index
        if start_index is None:
            start_index = torch.zeros(
                segment_mask.shape[0],
                dtype=torch.long,
                device=segment_mask.device,
            )
        start_index = start_index.to(segment_mask.device)
        opening_ply_threshold = (
            config.opening_ply_threshold if raw_start_index is not None else 0
        )
        eligible_mask = visible_content_segment_mask(
            visible_tokens,
            segment_ids,
            padding_mask,
            batch["targets"],
            pooled.shape[1],
            config.min_visible_content,
        )
        if config.use_supcon:
            targets_per_row = select_clustered_target_segments(
                eligible_mask,
                start_index,
                count=config.alone_targets_per_window,
                temporal_radius=config.temporal_radius,
                opening_ply_threshold=opening_ply_threshold,
                generator=generator,
            )
        else:
            targets_per_row = select_target_segments_multi(
                eligible_mask,
                count=config.alone_targets_per_window,
                generator=generator,
                start_index=start_index,
                opening_ply_threshold=opening_ply_threshold,
            )
        (
            alone_tokens,
            alone_segments,
            alone_padding,
            view_rows,
            view_targets,
        ) = extract_alone_views_multi(
            visible_tokens, segment_ids, padding_mask, targets_per_row
        )
        if alone_tokens.shape[0] == 0:
            total = config.mlm_weight * mlm_loss
            reconstruction = total
            components = {"mlm": mlm_loss.detach()}
            auxiliary = None
            if visible_identity is not None:
                auxiliary = config.visible_identity_weight * scale * visible_identity
                total = total + auxiliary
                components["visible_identity"] = visible_identity.detach()
            return TrainingLossParts(
                total=total,
                reconstruction=reconstruction,
                auxiliary=auxiliary,
                components=components,
            )
        use_content_views = (
            config.content_pooling or config.use_supcon or config.heads_enabled()
        )
        if use_content_views:
            alone_content, alone_state, _ = encode_views_alone(
                alone_tokens, alone_segments, alone_padding
            )
            alone_targets = alone_content[:, 0]
            alone_state = alone_state[:, 0] if needs_state else None
        else:
            alone_pooled, _ = encoder.encode(
                alone_tokens, alone_segments, alone_padding
            )
            alone_targets = alone_pooled[:, 0]
        window_targets = pooled[view_rows, view_targets]
        raw_segments = alone_tokens[:, 1 : 1 + SEGMENT_LEN].long()
        global_targets = segment_global_targets(raw_segments)

    total, components = auxiliary_losses(
        mlm_loss,
        embeddings,
        window_targets,
        alone_targets,
        config,
        step=step,
    )
    if visible_identity is not None:
        components["visible_identity"] = visible_identity
        total = total + config.visible_identity_weight * scale * visible_identity

    if config.use_supcon and config.nce_weight > 0:
        if (
            alone_targets is None
            or alone_tokens is None
            or view_rows is None
            or view_targets is None
        ):
            raise ValueError("SupCon requires alone views")
        rows_tensor = view_rows.detach().cpu()
        targets_tensor = view_targets.detach().cpu()
        rows = rows_tensor.tolist()
        targets = targets_tensor.tolist()
        game_ids = batch.get("game_id")
        start_index = batch.get("start_index")
        if game_ids is not None and start_index is not None:
            view_games = game_ids.detach().cpu()[rows_tensor].tolist()
            view_plies = (
                start_index.detach().cpu()[rows_tensor] + targets_tensor
            ).tolist()
        else:
            view_games = rows
            view_plies = targets
        positive, ignore = build_contrastive_masks(
            view_games,
            view_plies,
            temporal_radius=config.temporal_radius,
        )
        positive = positive.to(alone_targets.device)
        ignore = ignore.to(alone_targets.device)
        supcon = supcon_loss(
            alone_targets,
            positive,
            ignore_mask=ignore,
            temperature=config.nce_temperature,
        )
        components["supcon"] = supcon
        total = total + config.nce_weight * scale * supcon

    if config.heads_enabled():
        if encoder.aux_heads is None:
            raise ValueError("model was built without auxiliary heads")
        if alone_targets is None or alone_tokens is None:
            raise ValueError("auxiliary heads require alone views")
        aux_total, aux_components = auxiliary_head_losses(
            alone_targets,
            alone_state.detach() if alone_state is not None else None,
            global_targets,
            encoder.aux_heads,
            config.head_weights(),
        )
        components.update(aux_components)
        total = total + scale * aux_total

    reconstruction = config.mlm_weight * mlm_loss
    return TrainingLossParts(
        total=total,
        reconstruction=reconstruction,
        auxiliary=total - reconstruction,
        components={key: value.detach() for key, value in components.items()},
    )


def compute_training_loss(
    model,
    batch: dict[str, torch.Tensor],
    config: AuxiliaryLossConfig,
    step: int = 0,
    generator: torch.Generator | None = None,
    encode_views_fn=None,
    encode_views_alone_fn=None,
    content_hidden_fn=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the model and return the weighted total loss plus components."""
    parts = compute_training_loss_parts(
        model,
        batch,
        config,
        step=step,
        generator=generator,
        encode_views_fn=encode_views_fn,
        encode_views_alone_fn=encode_views_alone_fn,
        content_hidden_fn=content_hidden_fn,
    )
    return parts.total, parts.components
