# Handover: motif-supervised autoencoder training

**Date:** 2026-12-06
**Branch:** `feature/motif-supervised-bottleneck` (tip `a28e917`)
**Scope:** moving the 2.01M Gate G1 pilot and the planned 20–25M main runs to a
new GPU box.

---

## 1. Status at handover

Implemented and verified on the current box:

- P1 web readout: `MLP(z) → per-slot FiLM → grouped per-feature heads`
  (489 logits → 426 motif channels) plus result/Elo/plies metadata heads.
- Motif + metadata losses with a per-position visibility gate; the ten held-out
  motifs are excluded from supervision and reported separately.
- Clean second encoder pass for short windows (`N < 8`); masked pass stays
  reconstruction-only there; one `backward()` for the combined objective.
- 50/50 calibrated objective: `(1−α)·L_recon/s_recon + α·L_aux/s_aux`,
  α ramp 0→0.5 over 2,000 steps, `s_recon`/`s_aux` measured on 4 validation
  batches and frozen. Scales are stored in `last.pt` and reused on `--resume`.
- Gate G1 instrumentation:
  - `--grad-probe-every N`: `‖g_recon‖`, `‖g_aux‖`, ratio, cosine, and the same
    per parameter group (`encoder`, `bottleneck`, `decoder`, `head`, `motif`,
    `metadata_heads`), plus `ratio_normalized` that removes α and the scales.
  - `--motif-probe-batches K`: binary-feature AUC on a clean pass, split into
    supervised, held-out and per-family means.
- Native varlen attention (`torch.nn.attention.varlen`, works on sm_120) since
  flash-attn has no wheel for torch 2.14.
- `torch.compile` with `dynamic=True` and `capture_scalar_outputs=True`.

Verified: 1,406 unit tests pass (4 `test_archive_pipeline.py` failures are
environmental when a Ray head runs on the same host), CPU one-step smoke,
2-GPU one-step smoke with bf16 + compile + native attention + both probes,
120-step data/worker sweeps on local shards, and a FlashAttention-4 A/B (§7,
§8.7).

Gate G1 is **done and passes** — see `docs/experiments/gate_g1_2026-12-06.md`.
Reconstruction, gradient balance, and motif learning all clear their criteria
(P1 macro AUC **0.794**, 99 % of supervised binary features above chance), so
α stays 0.5.

**Architecture decision:** keep the single window bottleneck and P1 readout
(ADR-0002). A per-position readout control scored 0.792, no better than the
latent; the proposed per-position-latent variant is shelved.

**Instrumentation correction:** the motif probe was indexing the 489 head
logits with schema channel ids instead of scalar-logit positions, so every
`motif_probe_*` line logged before `b205fc9` is invalid (~0.5 for any model).
The probe is fixed and covered by a regression test.

Not done yet:

- **Motif-extractor definitions (deferred, do not fix during the screening).**
  `2b3f0e1` changed `LIN-07` (`bishop_diagonal_open`) and `ACT-27`
  (`bishop_outside_pawn_chain`) from "pawns anywhere on the diagonal" (the
  spec) to "the first blocker is a pawn", and `SPA-12` diverges on multi-queen
  positions. The pinned dataset was built before that commit with the old,
  spec-correct definitions, so it is kept as the contract: labels are valid,
  just slightly inaccurate for those channels. Re-running the ETL today would
  silently change them; a future run must either restore the whole-ray scan or
  document the new definition explicitly. A semantic audit of 17,761 positions
  found mismatches only in these six channels.- Optional held-out diagnostic: a slot-conditioned probe on `z` to see whether
  the latent carries the ten held-out motifs (the encoder does; the trained
  head does not).
- The 20M batch/VRAM sweep on the target GPU (needed before any 20–25M run).
- Data volume for 100k-step main runs.
- P2 ablation and frozen linear probes.

---

## 2. Current pod specification

| Item | Value |
|---|---|
| Provider / instance | vast.ai instance `64398795`, `ssh9.vast.ai:25990` |
| GPUs | 2× RTX 5070, 12,227 MiB each (24.4 GB total), **sm_120 (Blackwell consumer)** |
| CPUs | 128 vCPU (AMD EPYC 7702) |
| RAM | 64 GB |
| Disk | 100 GB overlay, 50 GB used at handover |
| Network | ~730 Mb/s down / ~295 Mb/s up (measured by vast.ai) |
| Driver / CUDA | 595.91.07 / CUDA 13.0 |
| Python | 3.11.18, `uv`-managed venv at `/workspace/chesspos/.venv` |
| torch | 2.14.1+cu130 (triton 3.8.0) |
| flash-attn | 2.x **not installed** (no torch 2.14 wheel). FA4 4.0.0b42 is installed but opt-in (`CHESSPOS_FLASH_ATTN4=1`) and slower in backward; see §8.7 |
| Attention path | `attention=native` (torch varlen FlashAttention kernel) |

Paths on the box:

- Code: `/workspace/chesspos`
- venv: `/workspace/chesspos/.venv` (run project modules with
  `PYTHONPATH=/workspace/chesspos .venv/bin/python -m src.run.…`)
- HF token: `/root/.hf_token` (never printed; `export HF_TOKEN=$(cat /root/.hf_token)`)
- Local full dataset snapshot: `/workspace/g1-data/datasets--patrickfrank1--chess-positions-with-features/snapshots/0c4166da459e1844adba5eff0ed0185288be506a` (11 GB)
- Legacy streaming cache: `/workspace/chesspos/data/hf-optimized`

Box gotchas:

- `/tmp` is a 16 GB tmpfs with a per-user quota that fails (`EDQUOT`) even with
  GBs free. Use `/workspace` or `/var/tmp`.
- A Ray ETL job (2024 feature extraction) may be running and using ~30–40 % of
  the CPUs. It is not part of training; do not kill it.
- `python3 -m src.run.train_masked_transformer --help` and the trainer import
  `mlflow` unconditionally; it must be installed even with tracking off.

### 2.1 New pod (provisioned 2026-12-06, replaces the 5070 box)

| Item | Value |
|---|---|
| Provider / instance | vast.ai instance `64441720`, offer `64068264`, `ssh://root@115.78.134.198:53007` |
| GPUs | 2× RTX 5070 Ti, 16,303 MiB each (32 GB total), **sm_120**, PCIe x16 |
| Price | **$0.317/h** (≈$0.49 per 1M training windows at batch 64) |
| CPUs / RAM | 20 cores, 62 GB |
| Disk | 200 GB overlay requested (3.2 TB available) |
| Network | ~890 Mb/s down/up; reliability 0.9947, Vietnam |
| Driver / CUDA | 595.104.02 / CUDA 13.2 |
| Python | conda env `/opt/conda/envs/chess` (3.11) |
| torch | 2.14.1+cu130 (triton 3.8); gcc 11.4 + `libcuda.so` symlink installed for `torch.compile` |
| Attention | `attention=native`, `flash=False` |
| Code | `/workspace/chesspos`, tip `adbc30c` |
| Data | `/workspace/g1-data/datasets--patrickfrank1--chess-positions-with-features/snapshots/612ce78efca57a7563496d03c1c37f4e4410d7c6` |

**The `pytorch/pytorch` image's system Python is 3.10 and cannot import the
repo** (`typing.NotRequired`). Use the conda env explicitly:

```bash
export PYTHONPATH=/workspace/chesspos
/opt/conda/envs/chess/bin/python -m src.run.train_masked_transformer ...
```

Measured 20.68M (`d512`, 6 enc + 3 dec, 8 heads, `ff1024`, latent 256),
`seq 2048`, bf16, `torch.compile`, grad checkpointing, local 53-shard data:

| Global batch | Per GPU | Peak VRAM | Padded tok/s | Note |
|---|---|---|---|---|
| 48 | 24 | 7.67 GB | 354,799 | |
| 64 | 32 | 9.97 GB | **369,009** | chosen: 5.5 GB eval headroom |
| 96 | 48 | 14.27 GB | 359,944 | 1.2 GB headroom, too tight |
| 112 | 56 | — | OOM | |

Throughput is flat from 48 to 96 (compute-bound, as expected). 369k padded
tok/s is ~2.4× the 2× RTX 5070 box (152k), i.e. **~180 windows/s**: 1M windows
≈ 1.5 h ≈ $0.49, a 30k-step screening run at batch 64 ≈ 3 h ≈ $0.95.

---

## 3. Code deployment

```bash
# on the new box
cd /workspace
git clone https://github.com/patrickfrank1/chesspos.git
cd chesspos
git fetch origin feature/motif-supervised-bottleneck
git reset --hard origin/feature/motif-supervised-bottleneck   # a28e917
```

Environment (system python; do not `uv sync`, the project pins a CPU torch
index):

```bash
export PYTHONPATH=/workspace/chesspos
export HF_TOKEN=$(cat /root/.hf_token)
export TORCHINDUCTOR_COMPILE_THREADS=1        # keeps compile workers sane in containers
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Dependencies (image `pytorch/pytorch`; check the installed torch first):

```bash
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
# sm_120 (12, 0) needs torch >= 2.8; this project pins 2.14.1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -q chess pyarrow huggingface_hub datasets ray einops mlflow
pip install -q -U brotli zstandard          # stale codecs break HF downloads
```

Verification (must print `attention=native` and `flash=False`):

```bash
cd /workspace/chesspos
.venv/bin/python -c "from torch.nn.attention.varlen import varlen_attn; print('native varlen ok')"
```

---

## 4. Training data

**Repo:** private dataset `patrickfrank1/chess-positions-with-features`
**Pinned source revision:** `d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6`
**Motif schema hash:** `ff4f1e76ad6e2864290814b5c0be733c6f80c4eef5e5fa0ba7d02eefd0d12d29`

| Split | Shards | Games | Tokens | Features | Positions |
|---|---|---|---|---|---|
| train | 53 | 2,293,562 | 0.91 GB | 11.72 GB | 176.2M |
| test | 39 | 639,387 | 0.25 GB | 3.28 GB | 49.4M |

Measured on the new box, 2026-12-06 (the earlier table in this document
understated the corpus by ~8× in positions; 257 game ids collide, 0.01 %).
One epoch is **one window per game**, not one per position: the streaming
reader yields ~2.29M windows per pass, each sampling a single span of a game.

Coverage of the pinned revision: `2023-01…05`, `2024-01…04/06/07` standard
rated, plus elite `2014-02…12` and `2015-01…12`. (The ETL config is named
"2023" but the revision also carries the elite and 2024 shards.)

Layout:

```
tokens/<source_revision>/<split>/lichess_.../batch_XXXX.parquet   # uint8_packed_v1, one blob per game
features/<schema_hash>/<source_revision>/<split>/lichess_.../batch_XXXX.parquet
  # one packed blob per game: n_positions × 387-byte fixed records, float32 features
  # + .complete.json markers; partial shards are never used
```

- 426 motif channels: 120 binary (bit-packed), 273 count (uint8), 22 numeric
  (float32), 9 categorical + 2 ordinal class ids.
- 10 held-out motifs (18 channels: 8 binary + 10 count): `MAT-06`, `PAW-07`,
  `SPA-02`, `STA-05`, `END-05` (clear); `KIN-30`, `PAW-06`, `ACT-25`, `LIN-22`,
  `TAC-17` (subtle).

**Recommendation: pre-download the snapshot and use `--optimized-dir`.**

On-the-fly streaming from the Hub has two problems in multi-rank runs:

1. Both ranks fetch the same shard into the same cache directory, and
   `optimized_delete=True` lets one rank delete a file the other still needs.
2. We observed HF downloads stalling at 0 B/s (0-byte `.incomplete` files, no
   HTTPS connections) while direct `hf_hub_download` was fast.

Pre-download once:

```python
from src.training.optimized_data import download_optimized_split
repo = "patrickfrank1/chess-positions-with-features"
rev = "d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6"
schema = "ff4f1e76ad6e2864290814b5c0be733c6f80c4eef5e5fa0ba7d02eefd0d12d29"
train_root, _ = download_optimized_split(repo, rev, "train", motif_schema_hash=schema,
                                         cache_dir="/workspace/g1-data", log=print)
test_root, _ = download_optimized_split(repo, rev, "test", motif_schema_hash=schema,
                                        cache_dir="/workspace/g1-data", log=print)
print(train_root)   # use this as --optimized-dir
```

Both calls return the same snapshot root; `--optimized-dir <that root>` with
`--streaming` reads local shards, disables fetch/delete, and keeps the GPU off
the network.

---

## 5. Model specification

### 5.1 Gate G1 pilot (2.01M)

| Setting | Value |
|---|---|
| Architecture | `attention_autoencoder` |
| Width / depth | `d_model 192`, 3 encoder + 1 decoder block, 6 heads (`head_dim 32`) |
| FFN / latent | `d_ff 640`, `latent_dim 192` |
| Motif head | `motif_hidden 192` |
| Slots | 30 at `--max-seq-len 2048` |
| Params | 2.009M (encoder 1.22M, bottleneck 0.15M, decoder 0.45M, LM head 10k, motif 181k, metadata 1k) |

Token stream: `CLS + (64 square tokens + turn + castle + en-passant + SEP) × N`,
vocab 52, packed as `uint8_packed_v1`; decoder reconstructs every content token
from the window latent only.

### 5.2 Upscale candidates (20–25M)

| Recipe | Params |
|---|---|
| `d448`, 6 enc + 3 dec, 8 heads, `ff1280`, latent 256, motif hidden 384 | 19.03M |
| `d512`, 6 enc + 3 dec, 8 heads, `ff1024`, latent 256, motif hidden 384 | 20.59M |
| `d512`, 7 enc + 3 dec, 8 heads, `ff1024`, latent 256, motif hidden 384 | 22.70M |
| `d512`, 6 enc + 3 dec, 8 heads, `ff1280`, latent 256, motif hidden 512 | 23.17M |
| `d512`, 7 enc + 3 dec, 8 heads, `ff1152`, latent 256, motif hidden 512 | 24.23M |
| production preset (`8+4`, DCA both, checkpointing) | 27.24M |

Recommendation: start screening at **20.6M** (`d512 6+3 ff1024`) because it
keeps the 2:1 encoder/decoder ratio of the production recipe and `head_dim 64`;
it is the cheapest config that is a real capacity step from 2M.

---

## 6. Training recipe

### 6.1 Objective

- Long windows (`N ≥ 8`): masked reconstruction + motif loss only on positions
  where all 67 tokens are unmasked.
- Short windows (`N < 8`, ~20 % of windows): masked pass for reconstruction; a
  second clean pass supervises every position.
- `L_aux = 0.9·L_motif + 0.1·L_meta`.
- Loss kinds: BCE (binary), `log1p` MSE (counts), scaled MSE (numeric),
  cross-entropy (categorical/ordinal).
- `α` ramps 0→0.5 over 2,000 steps; `s_recon`/`s_aux` calibrated on 4
  validation batches (`recon≈4.23`, `aux≈2.10` on this box) and frozen.
- Masking defaults: `p_rect 0.3` (30–70 % of squares, synchronized),
  `p_skip_gram 0.7` (10–50 % of boards visible), `p_single 0.15`,
  `p_few 0.09`.

### 6.2 Gate G1 launch (2M)

```bash
cd /workspace/chesspos
SNAP=/workspace/g1-data/datasets--patrickfrank1--chess-positions-with-features/snapshots/0c4166da459e1844adba5eff0ed0185288be506a
.venv/bin/python -u -m src.run.train_masked_transformer \
  --devices 2 --streaming \
  --optimized-dir "$SNAP" \
  --source-revision d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6 \
  --motif-schema-hash ff4f1e76ad6e2864290814b5c0be733c6f80c4eef5e5fa0ba7d02eefd0d12d29 \
  --model-arch attention_autoencoder --motif \
  --d-model 192 --n-layers 3 --n-heads 6 --d-ff 640 --latent-dim 192 \
  --n-decoder-layers 1 --motif-hidden 192 \
  --steps 5000 --batch-size 128 --max-seq-len 2048 --num-workers 4 \
  --lr 2e-4 --warmup 200 --bf16 --compile \
  --motif-alpha 0.5 --motif-alpha-warmup 2000 --motif-calibrate-batches 4 \
  --grad-probe-every 50 --grad-probe-rows 8 --motif-probe-batches 8 \
  --log-every 25 --eval-every 500 --eval-batches 8 \
  --eval-pool-games 512 --eval-pool-size 256 --eval-counterfactual 0 --no-full-eval \
  --save-every 1000 --no-freq-weighting \
  --upload-bucket patrickfrank1/chesspos-checkpoints --upload-prefix g1_2m_2023 \
  --checkpoint-dir /workspace/g1_2m_2023 --log-file /workspace/g1_2m_2023/train.log
```

Gate acceptance (§5.2 of `docs/plan_motif_supervised_bottleneck.md`):

- `‖g_aux‖/‖g_recon‖ ∈ [1/3, 3]` at the shared encoder/bottleneck, read at
  α≈0.5; `grad_ratio_normalized` makes the ramp steps comparable.
- `L_recon` and reconstruction accuracy/occupancy AUC improve.
- Motif macro AUC rises above chance; report the share of features above 0.5
  and the held-out AUC. `motif_probe_n_features` should be ~112 (binary,
  supervised) and `heldout_n_features` 8.
- If the ratio is outside the band, adjust `α`; the ratio moves roughly
  linearly with α for small changes.

---

## 7. Measured performance (current 2×5070 box)

| Config | Padded tok/s | VRAM / GPU | Notes |
|---|---|---|---|
| 2M, batch 96, 8 workers/rank, **remote streaming** | ~900k | 3.4 GB | network-stalled; downloads competed with the ETL |
| 2M, batch 128, **4 workers/rank**, local shards | 1.02–1.04M | 5.3 GB | 8 workers total; CPU 391 % ≈ 3.9 cores; PSS 11.5 GB |
| 2M, batch 128, **8 workers/rank**, local shards | 1.02–1.05M | 5.3 GB | no gain over 4 workers/rank |
| 2M, batch 256, 12 workers/rank, remote | ~400k | 9.8 GB | worse; allocator grew to 9.8 GB, too close to eval headroom |

Local shards change the picture: at batch 128 the loader saturates the GPU with
only 4 workers/rank (~1.0M padded tok/s ≈ 500 windows/s with 8 workers,
≈60–100 windows/s per worker). The remote-streaming rows were network-bound,
not CPU-bound.

Memory shape (PSS): each rank ≈ 2.0 GB, each DataLoader worker ≈ 0.5 GB.
Total run RAM ≈ `2 × (2 + 0.5·W) GB` (≈12 GB at 8 workers/rank).

`tokens/s` is computed with padded `max_seq_len` (2048). Real content is
~1,273 tokens/window, so windows/s ≈ `tok/s ÷ 1273`.

---

## 8. Considerations for the 20–25M run

### 8.1 VRAM is the binding constraint

- Weights + gradients + AdamW states at 20M: ≈40 MB + 80 MB + 160 MB ≈ 0.3 GB.
  **Activations dominate**, not parameters.
- With `--grad-checkpointing` (autoencoder default) and varlen flash attention
  (no S² mask), expect **batch 16–32 per GPU** at `seq 2048` on 12 GB. Measure
  with a 20-step run; do not assume.
- Leave ≥2 GB on GPU 0 for evaluation. `--memory-fraction 0.95` only caps the
  process; it does not reserve memory for eval.
- If the new box has 24/48 GB cards, scale batch until ~85 % VRAM at eval
  cadence, then stop. The plan's reference is batch 240 × 2048 on 48 GB.

### 8.2 The data loader stops being the bottleneck

Loader cost is per window and model-independent; GPU cost is per token and
scales ≈linearly with parameters. Going 2M → 20M makes the GPU ~10× slower per
token, so required windows/s drops ~10×:

| Model | est. tok/s (2 GPUs) | windows/s demand | loader supply @16 workers |
|---|---|---|---|
| 2M | 1.0M (measured, 8 local workers) | ~800 | ~800 (measured) |
| 6–7M | 250–350k | 200–275 | ~800 |
| 19–21M | 105–175k | 80–140 | ~800 |

So at 20M the loader is 5–10× oversupplied: keep **4–8 workers/rank** for
latency hiding, not throughput. Measured CPU at 2M: ~3.9 cores total (two ranks
at ~1.1 cores each plus eight workers at ~20 % each). RAM ~11.5 GB PSS.

### 8.3 Evaluation cost scales with the model

Reconstruction breakdown, latent swaps, motif AUC probe and retrieval all get
~10× slower. For the 20M run:

- `--eval-every 1000`, `--eval-batches 4`
- keep `--no-full-eval` for training; run `full_eval` once on the final
  checkpoint
- keep `--motif-probe-batches 4` (8 is fine but doubles probe time)

### 8.4 Time budget (2 GPUs, batch 48 global, seq 2048)

| Steps | est. wall clock at ~150k padded tok/s (batch 32–48) |
|---|---|
| 5,000 | ~0.6 h |
| 20,000 | ~2.4 h |
| 30,000 | ~3.6 h |

These are lower bounds on a 12 GB box; evaluation and checkpoint uploads add
time. The plan's main runs are 100k steps.

### 8.5 Checkpoints

- `last.pt` ≈ 250–350 MB at 20M (weights + optimizer + scheduler + eval extras).
- Save every 1,000–2,000 steps; upload to `patrickfrank1/chesspos-checkpoints`
  via `--upload-bucket`/`--upload-prefix`. Keep one final `last.pt` plus
  `best.pt`.
- `--resume` restores the stored `motif_scales`, so a restart does not silently
  recalibrate and shift the objective balance.

### 8.6 DDP

- `--devices N` re-execs under `torchrun`; `--batch-size` is **global** and is
  split evenly across ranks.
- Do not pass `--ddp-find-unused-params`; the motif path touches every head.
- The gradient probe runs on rank 0 only and uses the raw model, so it does not
  interact with the DDP reducer.

### 8.7 Attention kernel options (FA4 experiment, 2026-12-06)

`src/modeling/varlen.py` selects, in order: FlashAttention-4 (opt-in with
`CHESSPOS_FLASH_ATTN4=1`), flash-attn 2.x (when importable), torch's native
varlen kernel, then the SDPA loop. On this box flash-attn 2.x is absent, so
native is used.

FlashAttention-4 4.0.0b42 (CuTe DSL) was installed and A/B'd at the real
attention shapes (bf16, 1,273 tokens per window):

| shape | native fwd | FA4 fwd | native fwd+bwd | FA4 fwd+bwd |
|---|---|---|---|---|
| 2M, 128×1273, h6 d32 | 2.57 ms | 2.55 ms | 10.80 ms | **10.47 ms** |
| 20M, 48×1273, h8 d64 | 2.45 ms | 2.43 ms | 9.68 ms | **11.59 ms** |
| 20M, 96×1273, h8 d64 | 4.88 ms | 4.86 ms | 19.36 ms | **23.25 ms** |

Forward is identical; the FA4 backward is 3 % faster at `head_dim 32` but 20 %
slower at `head_dim 64` on sm_120. Attention is only ~3.4 % of training FLOPs
at 2M and ~0.7 % at 20M (`6N` model FLOPs vs `2.5·4·S·d` attention FLOPs), so
even a free attention kernel would change step time by a few percent at most.

**Conclusion: keep torch native varlen; FA4 does not meaningfully increase
throughput here.** The opt-in path stays for a future GPU class (SM100/B200)
or much longer sequences. If retried: FA4 offsets must be keyword arguments
(`qv` is the 4th positional parameter), it returns `(out, lse)`, it has no
dropout, and the first call JIT-compiles kernels (~6 s per shape). The package
pulls `nvidia-cutlass-dsl`, `quack-kernels`, `apache-tvm-ffi` and
`torch-c-dlpack-ext` into the venv.

### 8.9 20M hardware sizing and throughput levers (2× RTX 5070)

Measured on the pod with the 20.59M config (`d512`, 6 enc + 3 dec, 8 heads,
`ff1024`, latent 256), `seq 2048`, bf16, `torch.compile`, grad checkpointing on,
local 53-shard data:

| Batch (global) | Per GPU | VRAM | Padded tok/s | Note |
|---|---|---|---|---|
| 32 | 16 | 5.96 GB | **~152k** steady | chosen: 5.5 GB headroom for eval |
| 64 | 32 | 9.94 GB | ~52k in a 6-step probe | probe was compile-bound; batch 64 not pursued |

- Early probe intervals were dominated by inductor compilation; the steady
  20M run does **~152k padded tok/s** (≈95k real tokens/s), a batch-32 step of
  ~0.43 s. Budgets: 20k steps ≈ 2.4 h, 30k ≈ 3.6 h, plus evals every 2k.
- The model is compute-bound (GPU 65–100 %); larger batches do not raise
  tokens/s and only consume headroom.
- VRAM is activations, not parameters (weights + grads + AdamW ≈ 0.4 GB).
  Grad checkpointing is on by default. A no-checkpointing + `--loss-chunks 1`
  probe did not get past inductor recompilation in ~10 min (no steps), so it
  was abandoned and the run launched with checkpointing on.
- `torch.compile` is on (`dynamic=True`). Inductor logs *“Not enough SMs to use
  max_autotune_gemm mode”* on the 5070, so compile-mode tuning is not promising;
  keep the default.
- FA4 ties native varlen in forward and is 20 % slower in backward at
  `head_dim 64` (§8.7). Keep native.
- DataLoader: 4 workers/rank is enough (GPU-bound); ~4 CPU cores total.
- Padding is not a lever: encoder and decoder are varlen, so padded positions
  add no FLOPs. Reducing `max_seq_len` only changes window sampling.
- Evaluation gets expensive at 20M: use `--eval-every 2000 --eval-batches 4
  --motif-probe-batches 4 --no-full-eval`, full eval on the final checkpoint.
- Scaling to a larger card: VRAM grows ~0.12 GB per global batch unit (5.96 GB
  at 32, 9.94 GB at 64), so 24 GB ≈ batch 120, 48 GB ≈ batch 240 at the eval
  cadence. Throughput then follows the card's compute.

### 8.8 If the new box is not sm_120

- sm_89/sm_80 with torch 2.8+ can also use native varlen; check
  `attention=native` in the startup banner.
- If flash-attn 2.8.x has a matching wheel for the box's torch/CUDA/python, it
  is preferred automatically (`attention=flash_attn`).

---

## 9. Gotchas and fixes already in the branch

| Symptom | Cause / fix |
|---|---|
| `RuntimeError: size of tensor a (4) must match tensor b (30)` in the motif loss | fixed in `4482d4b`: short/long mixed batches kept the batch-wide target width; both views are now trimmed to the readout's slot count |
| Resume changes the loss balance | fixed: `motif_scales` stored in `last.pt`, restored on `--resume`, recalibration skipped |
| Training hangs before step 1 with 0-byte HF `.incomplete` files | multi-rank streaming fetch/delete race; pre-download and use `--optimized-dir` |
| `ImportError: select_varlen_backend` | was missing before `9a59b39`; branch tip is now self-contained |
| GPU 0 % with processes alive | check `nvidia-smi dmon` on both GPUs, `watchdog.log`, and the trainer `nohup.out`; usually data/network |
| `OSError: [Errno 122] Disk quota exceeded` on `/tmp` | use `/workspace` or `/var/tmp` |
| `pkill -f` kills its own ssh command | use bracket patterns, e.g. `pkill -f 'g1_2m_202[3]'`; never combine kill and relaunch in one ssh call |

---

## 10. Runbook on a new box

1. **Provision + install** (§3). Confirm `torch.cuda.get_device_capability()`
   and that native varlen imports.
2. **Code**: clone, `git reset --hard origin/feature/motif-supervised-bottleneck`.
3. **HF token**: `printf '%s' "$HF_TOKEN" | ssh … 'cat > /root/.hf_token && chmod 600 /root/.hf_token'`.
4. **Data**: run the `download_optimized_split` snippet (§4); note the snapshot
   root for `--optimized-dir`.
5. **Smoke** (2 steps, batch 2, `--steps 2 --eval-every 1 --grad-probe-every 1
   --motif-probe-batches 1`): confirm `params=2.01M`, `attention=native`,
   `grad_ratio*` and `motif_probe_*` lines, checkpoint written.
6. **Batch/worker sweep** at the target size: 20 steps per config, watch
   `vram_used_gb`, `gpu_util_pct`, `tokens/s`; pick a batch that leaves ≥2 GB
   free at eval.
7. **Launch detached** with a watchdog (resume loop) and verify with a separate
   ssh call:

   ```bash
   setsid nohup /workspace/watchdog_<run>.sh > /dev/null 2>&1 < /dev/null &
   ```

8. **Monitor**:

   ```bash
   tail -5 /workspace/<run>/train.log
   tail -3 /workspace/<run>/watchdog.log
   nvidia-smi dmon -s u -c 5 -d 1
   ```

9. **Sync + teardown** only after checkpoints are in the HF bucket; see the
   `vastai-training` skill for the one-shot shutdown script.

---

## 11. Readiness assessment

### 11.1 Gate G1 outcome (2026-12-06)

5,000 steps, 26 min 36 s, ~1.0M padded tok/s, checkpoints uploaded.

| Criterion | Result | Verdict |
|---|---|---|
| Reconstruction | val loss 0.873→0.705, occupancy AUC 0.705→0.787, swap delta 0.164→0.612 | pass |
| Gradient balance | encoder median 1.25 (50/51 in band), bottleneck 1.30 (49/51) | pass |
| Motif signal | P1 macro AUC **0.794**, 99.1 % of 104 binary features above chance | pass |

Keep `α = 0.5` and the single bottleneck (ADR-0002). The per-position readout
control scored 0.792, equivalent to the latent. The earlier 0.521 reading was
a probe-indexing bug, not a model failure. Details:
`docs/experiments/gate_g1_2026-12-06.md`.

### 11.2 Not ready yet: 20–25M runs

| Prerequisite | Status | Action |
|---|---|---|
| Target GPU known (VRAM, sm, torch) | **done** (§2.1) | 2× RTX 5070 Ti, 32 GB total, sm_120, torch 2.14.1+cu130 |
| 20M batch/VRAM sweep | **done** (§2.1) | batch 64 (9.97 GB, 369k padded tok/s, ~180 windows/s) |
| α from G1 | done | keep 0.5; the ratio is inside `[1/3, 3]` |
| Data volume for the target run | **decision needed** | see below |
| Eval/probe memory at 20M | not measured | part of the batch sweep |
| Checkpoint upload to the HF bucket | not exercised | the first G1 save verifies it |

**Data volume is no longer the constraint.** Measured on the new box: 53 train
shards, 2,293,562 games, 176.2M positions. A pass is **one window per game**
(~2.29M windows), and each window samples one span of a ~77-position game:

| Run | Windows | Epochs over the games |
|---|---|---|
| G1, 5k × 128 | 640k | 0.28 |
| Screening, 20k × 64 | 1.28M | 0.56 |
| Screening, 30k × 64 | 1.92M | 0.84 |
| Main, 100k × 64 | 6.4M | 2.8 |
| Main, 100k × 240 | 24M | 10.5 |

The screening runs see no game twice. The main run repeats games ~3× at batch
64 and ~10× at batch 240, so producing more shards is optional rather than a
blocker.

### 11.3 Recommended sequence

1. ~~G1: 5,000 steps~~ — done and passing; α stays 0.5.
2. ~~U diagnostic and architecture decision~~ — done: encoder hidden states
   decode motifs at 0.855 (held-out 0.893) and the corrected P1 is 0.794, so
   the single bottleneck is kept (ADR-0002). The per-position control adds
   nothing.
3. Optional: slot-conditioned probe on `z` for held-out transfer.
4. 20-step 20M batch/VRAM sweep on the target GPU; pick batch and workers.
5. 20–30k-step 20M screening (one seed) on the current 53-shard slice.
6. Only then decide on the 100k main runs and the data expansion.

---

## 12. Open decisions

1. G1 result: **passed**; α stays at 0.5.
2. Architecture: **decided** — one window bottleneck (ADR-0002).
3. Tier 2 data scope: **resolved** for screening — the pinned revision has 53
   shards / 2.29M games, enough for <1 epoch per screening run.
4. 20M config: `d512 6+3 ff1024` (20.6M) vs the deeper `7+3` (22.7M) for the
   screening sweep.
5. Token weighting for main runs: G1 uses `--no-freq-weighting` (skips a CPU
   unigram pass); main runs may want `--token-weight-preset invfreq`.
6. Data expansion: optional, not blocking. The current slice gives ~3 epochs
   at batch 64 for a 100k-step main run; more shards would only help the
   batch-240 variant (~10.5 epochs).
