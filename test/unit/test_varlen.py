import pytest
import torch

from bdd import given, then, when
from src.modeling.varlen import (
    NATIVE_VARLEN_AVAILABLE,
    cu_seqlens,
    flatten_valid,
    group_cu_seqlens,
    scatter_valid,
    select_varlen_backend,
    varlen_attention,
)


class TestFlattenValid:
    def test_matches_boolean_indexing_with_tail_padding(self):
        with given("a padded tensor and a tail-padded mask"):
            x = torch.randn(4, 6, 3)
            mask = torch.tensor(
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 1, 0],
                    [1, 0, 0, 0, 0, 0],
                ],
                dtype=torch.bool,
            )

        with when("the valid positions are flattened"):
            flat = flatten_valid(x, mask)

        with then("the result equals boolean indexing in row-major order"):
            assert torch.equal(flat, x[mask])
            assert flat.shape == (11, 3)
        return

    def test_matches_boolean_indexing_with_holes(self):
        with given("a mask with interior holes"):
            x = torch.randn(3, 5, 2)
            mask = torch.tensor(
                [
                    [1, 0, 1, 0, 1],
                    [0, 1, 0, 1, 0],
                    [1, 1, 0, 0, 1],
                ],
                dtype=torch.bool,
            )

        with when("the valid positions are flattened"):
            flat = flatten_valid(x, mask)

        with then("interior holes are still skipped in row-major order"):
            assert torch.equal(flat, x[mask])
        return


class TestScatterValid:
    def test_roundtrip_matches_boolean_assignment(self):
        with given("a padded tensor and an arbitrary mask"):
            x = torch.randn(3, 5, 2)
            mask = torch.tensor(
                [
                    [1, 0, 1, 0, 1],
                    [0, 1, 0, 1, 0],
                    [1, 1, 0, 0, 1],
                ],
                dtype=torch.bool,
            )

        with when("flattened values are scattered back"):
            out = scatter_valid(flatten_valid(x, mask), mask)

        with then("valid positions are restored and padding stays zero"):
            expected = torch.zeros_like(x)
            expected[mask] = x[mask]
            assert torch.equal(out, expected)
        return

    def test_handles_no_valid_tokens(self):
        with given("a mask with no valid positions"):
            x = torch.randn(2, 4, 3)
            mask = torch.zeros(2, 4, dtype=torch.bool)

        with when("flatten and scatter are applied"):
            flat = flatten_valid(x, mask)
            out = scatter_valid(flat, mask)

        with then("the results are empty and all-zero"):
            assert flat.shape == (0, 3)
            assert torch.equal(out, torch.zeros_like(x))
        return


class TestGroupCuSeqlens:
    def test_groups_by_row_and_segment_and_skips_empty_groups(self):
        with given("two rows with segment ids and holes in the valid mask"):
            segment_ids = torch.tensor(
                [
                    [0, 0, 0, 1, 1, 1, 1],
                    [0, 0, 1, 1, 1, 1, 1],
                ]
            )
            mask = torch.tensor(
                [
                    [1, 1, 0, 1, 1, 0, 1],
                    [1, 0, 1, 1, 1, 1, 0],
                ],
                dtype=torch.bool,
            )

        with when("the grouped cumulative offsets are built"):
            cu, max_len = group_cu_seqlens(mask, segment_ids, num_groups=2)

        with then("only non-empty segments are included in row-major order"):
            assert cu.tolist() == [0, 2, 5, 6, 10]
            assert max_len == 4
        return

    def test_uses_static_max_length_hint(self):
        with given("a grouped mask with a known upper bound"):
            segment_ids = torch.tensor([[0, 0, 0, 1, 1]])
            mask = torch.tensor([[1, 1, 0, 1, 0]], dtype=torch.bool)

        with when("a static maximum length is supplied"):
            _, max_len = group_cu_seqlens(
                mask, segment_ids, num_groups=2, max_len_hint=64
            )

        with then("the hint is returned without a device scalar sync"):
            assert max_len == 64
        return

    def test_returns_zero_offsets_when_nothing_is_valid(self):
        with given("an empty valid mask"):
            segment_ids = torch.zeros(2, 3, dtype=torch.long)
            mask = torch.zeros(2, 3, dtype=torch.bool)

        with when("the grouped cumulative offsets are built"):
            cu, max_len = group_cu_seqlens(mask, segment_ids, num_groups=2)

        with then("there is only the leading zero"):
            assert cu.tolist() == [0]
            assert max_len == 0
        return


class TestCuSeqlens:
    def test_max_length_is_a_static_upper_bound(self):
        with given("a mask whose longest valid row is shorter than the sequence"):
            mask = torch.tensor(
                [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]],
                dtype=torch.bool,
            )

        with when("the offsets are built"):
            cu, max_len = cu_seqlens(mask)

        with then("the maximum is the static sequence width and offsets are correct"):
            assert cu.tolist() == [0, 4, 6]
            assert max_len == 8
        return


class TestVarlenAttention:
    def test_supports_different_query_and_key_lengths(self):
        with given("query and key sequences with different segment lengths"):
            torch.manual_seed(0)
            q = torch.randn(5, 2, 4)
            k = torch.randn(8, 2, 4)
            v = torch.randn(8, 2, 4)
            cu_q = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
            cu_k = torch.tensor([0, 3, 4, 8], dtype=torch.int32)

        with when("varlen attention runs with separate offsets"):
            out = varlen_attention(
                q,
                k,
                v,
                cu_q,
                2,
                cu_seqlens_k=cu_k,
                max_seqlen_k=4,
            )

        with then("each query segment attends only its paired key segment"):
            expected = []
            for q_start, q_end, k_start, k_end in zip(
                cu_q[:-1].tolist(),
                cu_q[1:].tolist(),
                cu_k[:-1].tolist(),
                cu_k[1:].tolist(),
            ):
                attended = torch.nn.functional.scaled_dot_product_attention(
                    q[q_start:q_end].transpose(0, 1).unsqueeze(0),
                    k[k_start:k_end].transpose(0, 1).unsqueeze(0),
                    v[k_start:k_end].transpose(0, 1).unsqueeze(0),
                )
                expected.append(attended.squeeze(0).transpose(0, 1))
            assert torch.allclose(out, torch.cat(expected, dim=0), atol=1e-6)
        return


class TestBackendSelection:
    def test_prefers_flash_attn_when_the_package_is_installed(self):
        # Given CUDA bf16 tensors and the flash-attn package available
        # When the backend is selected
        backend = select_varlen_backend(
            is_cuda=True,
            dtype=torch.bfloat16,
            head_dim=64,
            flash_available=True,
            native_available=True,
        )

        # Then the flash-attn kernel wins
        with then("flash-attn has priority"):
            assert backend == "flash_attn"
        return

    def test_flash_attn4_wins_when_opted_in(self):
        # Given flash-attn-4 enabled alongside the other kernels
        # When the backend is selected
        backend = select_varlen_backend(
            is_cuda=True,
            dtype=torch.bfloat16,
            head_dim=64,
            flash_available=False,
            native_available=True,
            flash4_available=True,
        )

        # Then the opt-in kernel has priority
        with then("flash-attn-4 is selected"):
            assert backend == "flash_attn4"
        return

    def test_flash_attn4_is_ignored_when_unavailable(self):
        # Given flash-attn-4 not installed but flash-attn available
        # When the backend is selected
        backend = select_varlen_backend(
            is_cuda=True,
            dtype=torch.bfloat16,
            head_dim=64,
            flash_available=True,
            native_available=True,
            flash4_available=False,
        )

        # Then the stable flash-attn kernel is used
        with then("flash-attn keeps priority over the native kernel"):
            assert backend == "flash_attn"
        return

    def test_uses_native_varlen_when_flash_attn_is_missing(self):
        # Given CUDA bf16 tensors without the flash-attn package
        # When the backend is selected
        backend = select_varlen_backend(
            is_cuda=True,
            dtype=torch.bfloat16,
            head_dim=64,
            flash_available=False,
            native_available=True,
        )

        # Then torch's own varlen kernel is used
        with then("the native kernel fills the gap"):
            assert backend == "native"
        return

    def test_falls_back_to_sdpa_without_cuda_or_low_precision(self):
        # Given CPU tensors, and separately CUDA float32 tensors
        cpu = select_varlen_backend(
            is_cuda=False,
            dtype=torch.bfloat16,
            head_dim=64,
            flash_available=True,
            native_available=True,
        )
        fp32 = select_varlen_backend(
            is_cuda=True,
            dtype=torch.float32,
            head_dim=64,
            flash_available=True,
            native_available=True,
        )

        # Then the portable per-segment loop is kept
        with then("only CUDA half/bfloat16 tensors get a fused kernel"):
            assert cpu == "sdpa"
            assert fp32 == "sdpa"
        return


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not NATIVE_VARLEN_AVAILABLE, reason="needs native varlen")
class TestNativeVarlenAttention:
    def test_matches_the_per_segment_reference(self, monkeypatch):
        # Given two variable-length segments of CUDA bf16 tensors
        import src.modeling.varlen as varlen

        monkeypatch.setattr(varlen, "FLASH_AVAILABLE", False)
        torch.manual_seed(0)
        q = torch.randn(8, 2, 8, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(8, 2, 8, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(8, 2, 8, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")

        # When varlen attention runs through the native kernel
        out = varlen_attention(q, k, v, cu, 5)

        # Then it matches the per-segment SDPA reference
        with then("the native kernel agrees with the portable loop"):
            expected = []
            for start, end in [(0, 3), (3, 8)]:
                attended = torch.nn.functional.scaled_dot_product_attention(
                    q[start:end].transpose(0, 1).unsqueeze(0),
                    k[start:end].transpose(0, 1).unsqueeze(0),
                    v[start:end].transpose(0, 1).unsqueeze(0),
                )
                expected.append(attended.squeeze(0).transpose(0, 1))
            assert torch.allclose(out, torch.cat(expected), atol=2e-2)
        return

    def test_backpropagates_gradients(self, monkeypatch):
        # Given a CUDA bf16 query that requires gradients
        import src.modeling.varlen as varlen

        monkeypatch.setattr(varlen, "FLASH_AVAILABLE", False)
        q = torch.randn(
            6, 2, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(6, 2, 8, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(6, 2, 8, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor([0, 3, 6], dtype=torch.int32, device="cuda")

        # When the native kernel runs and backpropagates
        varlen_attention(q, k, v, cu, 3).sum().backward()

        # Then the query gradient is finite and non-zero
        with then("the fused kernel supports training"):
            assert q.grad is not None
            assert torch.isfinite(q.grad).all()
            assert q.grad.abs().sum() > 0
        return

    def test_rejects_head_dims_the_native_kernel_cannot_pad(self):
        # Given CUDA bf16 tensors with a 4-wide head
        # When the backend is selected
        backend = select_varlen_backend(
            is_cuda=True,
            dtype=torch.bfloat16,
            head_dim=4,
            flash_available=False,
            native_available=True,
        )

        # Then the portable loop is used instead of failing at runtime
        with then("head_dim must be a multiple of 8 for the fused kernel"):
            assert backend == "sdpa"
        return
