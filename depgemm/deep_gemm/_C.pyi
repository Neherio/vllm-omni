# Stubs for module: _C

from typing import Any, Optional
import torch


def aclnn_fp8_fp4_gemm_nt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    disable_ue8m0_cast: bool = False
) -> None:
    """
    ACLNN-backed dense low-precision GEMM: D = A @ B^T (+ C).

    Computes the product through aclnnQuantMatmulV5 using MX (ue8m0) scale factors;
    supports recipe [m, n, k] = [1, 1, 32] only, gran_mn != 1 will be rejected by aclnn.
    supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is not supported, see the table below).
    Operands are passed in their natural orientation (aclnn honours their real
    strides), while each scale factor follows its operand's physical major. The
    `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two
    operands (see the per-argument shapes below). Requires K to be a multiple of 64.

    | A dtype | A major | B dtype | B major | ok?     | reason                                            |
    |---------|---------|---------|---------|---------|---------------------------------------------------|
    | fp8     | *       | fp8     | *       | **yes** | W8A8: any major, bf16 or fp32 output              |
    | fp4     | *       | fp4     | *       | **yes** | W4A4: any major, bf16 or fp32 output              |
    | fp8     | K       | fp4     | K       | **yes** | A8W4 (NT); bf16/fp16 output only (fp32 rejected)  |
    | fp8     | K       | fp4     | MN      | **no**  | A8W4 ND only support transposeX2 is true          |
    | fp8     | MN      | fp4     | *       | **no**  | Only support transposeX1 is false                 |
    | fp4     | *       | fp8     | *       | **no**  | Invalid x1 or x2 dtype (fp4 must be x2, not x1)    |

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        d: shape [M, N], bf16 or fp32.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
    """
    ...


def aclnn_fp8_fp4_gemm_nn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    disable_ue8m0_cast: bool = False
) -> None:
    """
    ACLNN-backed dense low-precision GEMM: D = A @ B^T (+ C).

    Computes the product through aclnnQuantMatmulV5 using MX (ue8m0) scale factors;
    supports recipe [m, n, k] = [1, 1, 32] only, gran_mn != 1 will be rejected by aclnn.
    supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is not supported, see the table below).
    Operands are passed in their natural orientation (aclnn honours their real
    strides), while each scale factor follows its operand's physical major. The
    `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two
    operands (see the per-argument shapes below). Requires K to be a multiple of 64.

    | A dtype | A major | B dtype | B major | ok?     | reason                                            |
    |---------|---------|---------|---------|---------|---------------------------------------------------|
    | fp8     | *       | fp8     | *       | **yes** | W8A8: any major, bf16 or fp32 output              |
    | fp4     | *       | fp4     | *       | **yes** | W4A4: any major, bf16 or fp32 output              |
    | fp8     | K       | fp4     | K       | **yes** | A8W4 (NT); bf16/fp16 output only (fp32 rejected)  |
    | fp8     | K       | fp4     | MN      | **no**  | A8W4 ND only support transposeX2 is true          |
    | fp8     | MN      | fp4     | *       | **no**  | Only support transposeX1 is false                 |
    | fp4     | *       | fp8     | *       | **no**  | Invalid x1 or x2 dtype (fp4 must be x2, not x1)    |

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        d: shape [M, N], bf16 or fp32.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
    """
    ...


def aclnn_fp8_fp4_gemm_tn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    disable_ue8m0_cast: bool = False
) -> None:
    """
    ACLNN-backed dense low-precision GEMM: D = A @ B^T (+ C).

    Computes the product through aclnnQuantMatmulV5 using MX (ue8m0) scale factors;
    supports recipe [m, n, k] = [1, 1, 32] only, gran_mn != 1 will be rejected by aclnn.
    supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is not supported, see the table below).
    Operands are passed in their natural orientation (aclnn honours their real
    strides), while each scale factor follows its operand's physical major. The
    `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two
    operands (see the per-argument shapes below). Requires K to be a multiple of 64.

    | A dtype | A major | B dtype | B major | ok?     | reason                                            |
    |---------|---------|---------|---------|---------|---------------------------------------------------|
    | fp8     | *       | fp8     | *       | **yes** | W8A8: any major, bf16 or fp32 output              |
    | fp4     | *       | fp4     | *       | **yes** | W4A4: any major, bf16 or fp32 output              |
    | fp8     | K       | fp4     | K       | **yes** | A8W4 (NT); bf16/fp16 output only (fp32 rejected)  |
    | fp8     | K       | fp4     | MN      | **no**  | A8W4 ND only support transposeX2 is true          |
    | fp8     | MN      | fp4     | *       | **no**  | Only support transposeX1 is false                 |
    | fp4     | *       | fp8     | *       | **no**  | Invalid x1 or x2 dtype (fp4 must be x2, not x1)    |

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        d: shape [M, N], bf16 or fp32.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
    """
    ...


def aclnn_fp8_fp4_gemm_tt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    disable_ue8m0_cast: bool = False
) -> None:
    """
    ACLNN-backed dense low-precision GEMM: D = A @ B^T (+ C).

    Computes the product through aclnnQuantMatmulV5 using MX (ue8m0) scale factors;
    supports recipe [m, n, k] = [1, 1, 32] only, gran_mn != 1 will be rejected by aclnn.
    supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is not supported, see the table below).
    Operands are passed in their natural orientation (aclnn honours their real
    strides), while each scale factor follows its operand's physical major. The
    `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two
    operands (see the per-argument shapes below). Requires K to be a multiple of 64.

    | A dtype | A major | B dtype | B major | ok?     | reason                                            |
    |---------|---------|---------|---------|---------|---------------------------------------------------|
    | fp8     | *       | fp8     | *       | **yes** | W8A8: any major, bf16 or fp32 output              |
    | fp4     | *       | fp4     | *       | **yes** | W4A4: any major, bf16 or fp32 output              |
    | fp8     | K       | fp4     | K       | **yes** | A8W4 (NT); bf16/fp16 output only (fp32 rejected)  |
    | fp8     | K       | fp4     | MN      | **no**  | A8W4 ND only support transposeX2 is true          |
    | fp8     | MN      | fp4     | *       | **no**  | Only support transposeX1 is false                 |
    | fp4     | *       | fp8     | *       | **no**  | Invalid x1 or x2 dtype (fp4 must be x2, not x1)    |

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        d: shape [M, N], bf16 or fp32.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
    """
    ...


def aclnn_bf16_gemm_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def aclnn_bf16_gemm_nn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def aclnn_bf16_gemm_tn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def aclnn_bf16_gemm_tt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def batched_syrk(
    a: torch.Tensor,
    d: torch.Tensor
) -> None:
    """D = A @ A.mT for BF16 A and D, with either 2D or batched 3D tensors."""
    ...


def batched_symm(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor
) -> None: ...


def get_sparse_mqa_logits_metadata(
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    num_kv_tokens: int,
    sparse_kv_block_indices: torch.Tensor,
    qk_dtype: Any,
    sparse_block_kv: int
) -> torch.Tensor:
    """
    Only the context-derived prefix is used; its block IDs must be strictly increasing and in range.
    Block i starts at i * sparse_block_kv + ks % sparse_block_kv. Padding may repeat.
    These device-data contracts are caller-owned and are not checked at runtime.
    """
    ...


def _get_paged_sparse_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    page_kv: int,
    sparse_kv_block_indices: torch.Tensor,
    qk_dtype: Any,
    sparse_block_kv: int
) -> torch.Tensor:
    """
    Only the context-derived prefix is used; its logical block IDs must be strictly increasing and in range.
    Queries of a request must be consecutive and agree on the page mapping; referenced pages must exist.
    These device-data contracts are caller-owned and are not checked at runtime. Padding may repeat.
    """
    ...


def _fp8_fp4_paged_sparse_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    metadata: torch.Tensor,
    is_first: bool,
    num_max_sparse_blocks: int,
    sparse_block_kv: int
) -> torch.Tensor:
    """
    NOTES: FIRST caches KV in metadata; REUSE reads this snapshot, not the current raw KV.
    Regenerate metadata after changing KV contents, even if the sparse indices are unchanged.
    """
    ...


def fp8_fp4_sparse_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    metadata: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int
) -> torch.Tensor:
    """
    KV is token-major (DATA, SF), without packed tail padding.
    Block i starts at i * sparse_block_kv + ks % sparse_block_kv for each query.
    """
    ...


def fp8_fp4_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    max_seqlen_k: int
) -> torch.Tensor: ...


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    num_heads: int,
    indices: torch.Tensor
) -> torch.Tensor: ...


def fp8_fp4_paged_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    indices: torch.Tensor,
    use_ascend_kv_layout: bool = False
) -> torch.Tensor: ...


def einsum(
    expr: str,
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    use_cublaslt: bool = False,
    epilogue: Any = None
) -> None:
    """
    Batched bfloat16 einsum over a fixed set of contraction expressions.

    Permutes the operands and dispatches to a batched bf16 GEMM. Dimensions:
    b = batch, h = head, d / r = feature dims.

    Args:
        expr: the einsum contraction string. Supported values (any other raises):
            "bhr,hdr->bhd":  a [b, h, r], b [h, d, r] -> d [b, h, d]
            "bhd,hdr->bhr":  a [b, h, d], b [h, d, r] -> d [b, h, r]
            "bhd,bhr->hdr":  a [b, h, d], b [b, h, r] -> d [h, d, r]
        a: bf16. Shape matches the first term of `expr`.
        b: bf16. Shape matches the second term of `expr`.
        d: output tensor, bf16 or fp32. Shape matches the result term of `expr`.
        c: if present, the kernel computes C += einsum(expr, a, b), otherwise computes D = einsum(expr, a, b)
        use_cublaslt: if true, route to the Ascend einsum kernel; not implemented yet, so it raises.
    """
    ...


def fp8_bmm(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: Any,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = (1, 1, 32),
    compiled_dims: str = "nk",
    epilogue: Any = None
) -> None:
    """
    Batched FP8 GEMM: D[i] = A[i] @ B[i]^T (+ C[i]) for each batch i.

    Args:
        a: (A, sfA) tuple.
            * **A**: [B, M, K], fp8_e4m3
            * **sfA**: [B, ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0
        b: (B, sfB) tuple.
            * **B**: [B, N, K], fp8_e4m3
            * **sfB**: [B, ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0
        d: shape [B, M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd), FP8StochasticRounding(sfd), or a (D, SFD) pair.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k).
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
    """
    ...


def bf16_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "nk",
    epilogue: Any = None
) -> None:
    """
    Batched bfloat16 GEMM: D[i] = A[i] @ B[i]^T (+ C[i]) for each batch i.

    Args:
        a: A, [B, M, K], bf16
        b: B, [B, N, K], bf16
        d: [B, M, N], bf16 or fp32.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
    """
    ...


def fp8_einsum(
    expr: str,
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: Any,
    c: Optional[torch.Tensor] = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    epilogue: Any = None
) -> None:
    """
    FP8 einsum over a fixed set of contraction expressions.

    Permutes the operands (and their scale factors) and dispatches to a batched fp8
    GEMM. Dimensions: b = batch, h = head, d / r = feature dims.

    Args:
        expr: the einsum contraction string. Supported values (any other raises):
            "bhr,hdr->bhd":  a [b, h, r], b [h, d, r] -> d [b, h, d]
            "bhd,hdr->bhr":  a [b, h, d], b [h, d, r] -> d [b, h, r]
            "bhd,bhr->hdr":  a [b, h, d], b [b, h, r] -> d [h, d, r]
        a: (A, sfA) tuple.
            * **A**: fp8_e4m3, shape matches the first term of `expr`.
            * **sfA**: fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        b: (B, sfB) tuple.
            * **B**: fp8_e4m3, shape matches the second term of `expr`.
            * **sfB**: fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel will panic
        d: bf16/fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd); forward also accepts a (D, SFD) pair.
        c: if present, the kernel computes C += einsum(expr, a, b), otherwise computes D = einsum(expr, a, b)
        recipe: combined quantization granularity (gran_m, gran_n, gran_k).
    """
    ...


def fp8_fp4_gemm_nt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_fp4_gemm_nn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_fp4_gemm_tn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "mn",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_fp4_gemm_tt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "mn",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def m_grouped_fp8_fp4_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous low-precision GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by
    `grouped_layout`. Supports **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype
    combinations (**fp4xfp8** is no longer supported; the concrete kernel is dispatched
    from the operand dtypes).

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [G, N, K] (nt) or [G, K, N] (nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [G, ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions are baked in as compile-time constants.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...


def m_grouped_fp8_fp4_gemm_nn_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous low-precision GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by
    `grouped_layout`. Supports **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype
    combinations (**fp4xfp8** is no longer supported; the concrete kernel is dispatched
    from the operand dtypes).

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [G, N, K] (nt) or [G, K, N] (nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [G, ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions are baked in as compile-time constants.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...


def k_grouped_fp8_gemm_tn_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    ks_cpu: Optional[list[int]],
    grouped_layout: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    compiled_dims: str = "mn",
    use_psum_layout: bool = True,
    epilogue: Any = None
) -> None:
    """
    K-grouped contiguous low-precision GEMM producing D of shape [G, M, N].

    Contraction along K is split into G groups whose sizes are given by `ks_cpu`;
    operands are passed in the `tn` (transposed) layout. Supports **fp8xfp8**, **fp4xfp4**
    and **fp8xfp4** operand dtype combinations (**fp4xfp8** is no longer supported;
    the concrete kernel is dispatched from the operand dtypes).

    Args:
        a: (A, sfA) tuple.
            * **A**: [K, M] (tn), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [K, N] (tn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [G, M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        ks_cpu: optional [G], int (on CPU). Per-group K sizes.
        grouped_layout: [G], int32. Per-group layout describing the contiguous K partition.
        c: optional [G, M, N] tensor with the same dtype as D; computes D = A @ B + C.
        recipe: combined quantization granularity (gran_m, gran_n, gran_k).
        compiled_dims: which dimensions are baked in as compile-time constants.
        use_psum_layout: must be true; selects the partial-sum output layout path.
    """
    ...


def k_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    ks_cpu: Optional[list[int]],
    grouped_layout: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    compiled_dims: str = "mn",
    use_psum_layout: bool = True,
    epilogue: Any = None
) -> None:
    """
    Deprecated K-grouped low-precision GEMM in the `nt` layout.

    Takes A of shape [M, K] and B of shape [N, K], transposes them into [K, M] and
    [K, N] and forwards to `k_grouped_fp8_gemm_tn_contiguous`. Prefer calling the
    `tn` variant directly with already-transposed operands.
    """
    ...


def bf16_gemm_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "nk",
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Dense bfloat16 GEMM: D = A @ B^T (+ C).

    The `nt` / `nn` / `tn` / `tt` binding suffix selects the logical shape of the two operands.

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16 or fp32.
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def bf16_gemm_nn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "nk",
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Dense bfloat16 GEMM: D = A @ B^T (+ C).

    The `nt` / `nn` / `tn` / `tt` binding suffix selects the logical shape of the two operands.

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16 or fp32.
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def bf16_gemm_tn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "mn",
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Dense bfloat16 GEMM: D = A @ B^T (+ C).

    The `nt` / `nn` / `tn` / `tt` binding suffix selects the logical shape of the two operands.

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16 or fp32.
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def bf16_gemm_tt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "mn",
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Dense bfloat16 GEMM: D = A @ B^T (+ C).

    The `nt` / `nn` / `tn` / `tt` binding suffix selects the logical shape of the two operands.

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16 or fp32.
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    compiled_dims: str = "nk",
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous bfloat16 GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by `grouped_layout`.

    Args:
        a: [M, K] (nt/nn), bf16
        b: [G, N, K] (nt) or [G, K, N] (nn), bf16
        d: [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        compiled_dims: which dimensions are baked in as compile-time constants.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...


def m_grouped_bf16_gemm_nn_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    compiled_dims: str = "nk",
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous bfloat16 GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by `grouped_layout`.

    Args:
        a: [M, K] (nt/nn), bf16
        b: [G, N, K] (nt) or [G, K, N] (nn), bf16
        d: [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        compiled_dims: which dimensions are baked in as compile-time constants.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...


def k_grouped_bf16_gemm_tn_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    ks_cpu: Optional[list[int]],
    grouped_layout: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    compiled_dims: str = "mn",
    use_psum_layout: bool = True,
    epilogue: Any = None
) -> None:
    """
    K-grouped contiguous bfloat16 GEMM producing D of shape [G, M, N].

    Contraction along K is split into G groups whose sizes are given by `ks_cpu` and grouped_layout;
    operands are passed in the `tn` (transposed) layout.

    Args:
        a: [K, M] (tn), bf16
        b: [K, N] (tn), bf16
        d: [G, M, N], bf16 or fp32.
        ks_cpu: optional [G], int (on CPU). Per-group K sizes.
        grouped_layout: [G], int32. Per-group layout describing the contiguous K partition.
        c: optional [G, M, N] tensor with the same dtype as D; computes D = A @ B + C.
        compiled_dims: which dimensions are baked in as compile-time constants.
        use_psum_layout: must be true; selects the partial-sum output layout path.
    """
    ...


def transform_sf_into_required_layout(
    sf: torch.Tensor,
    mn: int,
    k: int,
    recipe: tuple[int, int, int],
    num_groups: Optional[int] = None,
    is_sfa: Optional[bool] = None,
    disable_ue8m0_cast: bool = False,
    psum_layout: Optional[torch.Tensor] = None
) -> torch.Tensor: ...


def transform_k_grouped_sf_into_required_layout(
    sf: torch.Tensor,
    mn: int,
    k: int,
    recipe: tuple[int, int, int],
    is_sfa: Optional[bool],
    psum_layout: torch.Tensor
) -> torch.Tensor: ...


def bf16_mega_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_topk: int,
    use_shared_as_routed: bool,
    num_shared_experts: int,
    routed_scaling_factor: float,
    ep_rank: int,
    scoring_func: str = "sqrtsoftplus",
    mask: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    image_bias: Optional[torch.Tensor] = None,
    image_token_mask: Optional[torch.Tensor] = None,
    fix_routing_mask: Optional[torch.Tensor] = None,
    to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None,
    unmapped_topk_idx: Optional[torch.Tensor] = None,
    force_random: Optional[torch.Tensor] = None,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None
) -> tuple[torch.Tensor, torch.Tensor]: ...


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    new_residual: torch.Tensor,
    new_prev_mix: torch.Tensor,
    new_post_mix: torch.Tensor,
    new_comb_res_mix: torch.Tensor,
    y_bf16: Optional[torch.Tensor] = None,
    y_fp8: Optional[torch.Tensor] = None,
    y_gemm_sf: Optional[torch.Tensor] = None,
    y_routed_sf: Optional[torch.Tensor] = None,
    y_shared_sf: Optional[torch.Tensor] = None,
    shared_sf_block_m: int = 0
) -> None:
    """

     * Execute shifted mHC, write the next residual/mixes, and apply
     * RMSNorm with optional FP8 E4M3 quantization. T is the token count; H is hidden.
     *
     * Inputs:
     *     x                    [T,H]                           BF16
     *     residual             [T,hc_mult,H]                   BF16
     *     shifted_prev_mix     [T,hc_mult,1]                   FP32
     *     post_mix             [T,hc_mult,1]                   FP32
     *     comb_res_mix         [T,hc_mult,hc_mult]             FP32
     *     fn                   [hc_mult*(hc_mult+2),hc_mult*H] FP32
     *     mix_scales           [3]                             FP32 (pre, post, comb)
     *     mix_bases            [hc_mult*(hc_mult+2)]           FP32 (pre, post, comb)
     *     rmsnorm_weight       [H]                             BF16
     *
     * Scalars:
     *     hc_mult              Number of HC routes; currently must be 4.
     *     hc_norm_eps          Epsilon for HC RMS normalization before mix logits.
     *     hc_pre_eps           Added after the pre-mix sigmoid.
     *     hc_post_scale        Multiplies the post-mix sigmoid.
     *     sinkhorn_eps         Epsilon for comb-mix Sinkhorn normalization.
     *     num_sinkhorn_iters   Number of Sinkhorn iterations; must be positive.
     *     rmsnorm_eps          Epsilon for output RMS normalization.
     *     rmsnorm_scale        Multiplies the output RMSNorm weight.
     *
     * Preallocated outputs:
     *     new_residual         [T,hc_mult,H]                   BF16
     *     new_prev_mix         [T,hc_mult,1]                   FP32
     *     new_post_mix         [T,hc_mult,1]                   FP32
     *     new_comb_res_mix     [T,hc_mult,hc_mult]             FP32
     *     y_bf16               [T,H] BF16 | None
     *     y_fp8                [T,H] float8_e4m3fn | None
     *     y_gemm_sf            [T,H/64] int16 column-major | None
     *     y_routed_sf          [T,H/64] int16 row-major | None
     *     y_shared_sf          Must be None on Ascend
     *
     * Returns None; results are written into the supplied output tensors.
     *
     * shifted_prev_mix supplies the previous sublayer's pre-mix for PreApply;
     * new_prev_mix receives the newly computed coefficients for the next sublayer.
     * y_bf16 and y_fp8 are independent optional outputs; at least one is required.
     * With y_fp8, supply exactly one of y_gemm_sf and y_routed_sf. FP8 is quantized
     * from the normalized value rounded to BF16, including FP8-only output.
     *
     * Each SF covers 32 H elements; two adjacent UE8M0 exponent bytes are packed
     * into one int16. y_routed_sf must be contiguous; y_gemm_sf must have
     * stride(0) == 1 and stride(1) >= T and divisible by 4.
     * Ascend MegaMoE shares routed SF with its shared experts; a separate
     * y_shared_sf is unsupported and shared_sf_block_m must be 0.
     * All other tensors must be contiguous. All tensors must share one NPU device,
     * or all be meta tensors in dry-run, which compiles without loading or launching.
     * H must be a positive multiple of 1024 and fit the kernel UB layout; T must fit in int32.
     * Nonempty execution requires 32 AI cores; T == 0 returns after validation.
    """
    ...


def get_symm_buffer_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    mma_type: str,
    activation: str,
    num_shared_experts: int = 0
) -> Any: ...


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights_tuple: tuple[torch.Tensor, torch.Tensor],
    l2_weights_tuple: tuple[torch.Tensor, torch.Tensor],
    shared_l1_weights_tuple_opt: Optional[tuple[torch.Tensor, torch.Tensor]],
    shared_l2_weights_tuple_opt: Optional[tuple[torch.Tensor, torch.Tensor]],
    cumulative_local_expert_recv_stats: Optional[torch.Tensor],
    sym_buffer: Any,
    sym_buffer_ptrs: list[int],
    rank_idx: int,
    num_max_tokens_per_rank: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int,
    recipe: tuple[int, int, int],
    activation: str,
    activation_clamp_opt: Optional[float],
    fast_math: bool,
    rms_weight: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    low_latency: Optional[bool] = None
) -> None: ...


def get_num_sms() -> int: ...


def set_num_sms(
    n: int
) -> None: ...


def set_npu_arch(
    arch: int
) -> None: ...


def get_npu_arch() -> int: ...


def set_mk_alignment_for_contiguous_layout(
    value: int
) -> None: ...


def get_mk_alignment_for_contiguous_layout() -> int: ...


def get_theoretical_mk_alignment_for_contiguous_layout() -> int: ...


def init(
    version: str,
    library_root_path: str
) -> None: ...


def set_dry_run(
    value: bool
) -> None: ...


def get_dry_run() -> bool: ...


def use_deterministic_algorithms(
    enabled: bool
) -> None: ...


def get_deterministic_algorithms() -> bool: ...


def npu_sleep(
    sleep_cycles: int,
    *,
    marker: int = 0
) -> None: ...


def cublaslt_gemm_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def cublaslt_gemm_nn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def cublaslt_gemm_tn(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def cublaslt_gemm_tt(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None
) -> None:
    """
    ACLNN-backed dense bfloat16 GEMM: D = A @ B^T (+ C).

    Uses aclnnMatmul when `c` is absent, or aclnnInplaceAddmm to compute
    D = C + A @ B^T when `c` is provided. The `nt` / `nn` / `tn` / `tt` binding
    suffix selects the logical shape of the two operands (see the shapes below).

    Args:
        a: [M, K] (nt/nn) or [K, M] (tn/tt), bf16
        b: [N, K] (nt/tt) or [K, N] (tn/nn), bf16
        d: [M, N], bf16.
        c: if present, the kernel computes C += A @ B, otherwise computes D = A @ B
    """
    ...


def fp8_gemm_nt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_gemm_nn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_gemm_tn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "mn",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def fp8_gemm_tt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "mn",
    disable_ue8m0_cast: bool = False,
    alpha: Optional[float] = None,
    epilogue: Any = None
) -> None:
    """
    Generic dense low-precision GEMM: D = A @ B^T (+ C).

    Supports the **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype combinations
    (**fp4xfp8** is no longer supported);
    The `nt` / `nn` / `tn` / `tt` binding suffix selects the **logical shape** of the two operands

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn) or [K, M] (tn/tt), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [N, K] (nt/tt) or [K, N] (tn/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32, or FP8 with FP8Quantization(sfd) or FP8StochasticRounding(sfd).
        c: optional tensor with D's dtype; alias D with the same shape for accumulation, or pass a separate contiguous [1, N] bias.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions (e.g. "mn" or "nk") are baked in as compile-time constants for the kernel.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        alpha: optional multiplier applied to A @ B before accumulation; cannot be combined with bias.
    """
    ...


def m_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous low-precision GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by
    `grouped_layout`. Supports **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype
    combinations (**fp4xfp8** is no longer supported; the concrete kernel is dispatched
    from the operand dtypes).

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [G, N, K] (nt) or [G, K, N] (nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [G, ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions are baked in as compile-time constants.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...


def m_grouped_fp8_gemm_nn_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
    recipe_a: Optional[tuple[int, int]] = None,
    recipe_b: Optional[tuple[int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
    use_psum_layout: bool = True,
    ensure_zero_padding: bool = True,
    expected_m_for_psum_layout: Optional[int] = None,
    epilogue: Any = None
) -> None:
    """
    M-grouped contiguous low-precision GEMM with D = A @ B^T.

    The rows of A are partitioned into G groups stored contiguously, while B is a
    per-group stack of shape [G, N, K]; group boundaries are described by
    `grouped_layout`. Supports **fp8xfp8**, **fp4xfp4** and **fp8xfp4** operand dtype
    combinations (**fp4xfp8** is no longer supported; the concrete kernel is dispatched
    from the operand dtypes).

    Args:
        a: (A, sfA) tuple.
            * **A**: [M, K] (nt/nn), fp8_e4m3 or fp4_e2m1x2
            * **sfA**: [ceil(M / gran_m), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfA is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        b: (B, sfB) tuple.
            * **B**: [G, N, K] (nt) or [G, K, N] (nn), fp8_e4m3 or fp4_e2m1x2
            * **sfB**: [G, ceil(N / gran_n), ceil(K / gran_k)], fp32 or short (packed ue8m0), in any major
            * **NOTE**: when sfB is fp32, only 8-bit exponential is used, 23-bit mantissa must be 0, otherwise the kernel
            will panic
        d: shape [M, N], bf16 or fp32.
        grouped_layout: [G], int32. Per-group row counts describing the contiguous partition of A.
        recipe: optional combined quantization granularity (gran_m, gran_n, gran_k);
            mutually exclusive with recipe_a / recipe_b.
        recipe_a: optional per-operand granularity (gran_mn, gran_k) for A.
        recipe_b: optional per-operand granularity (gran_mn, gran_k) for B.
        compiled_dims: which dimensions are baked in as compile-time constants.
        disable_ue8m0_cast: when true, forbid casting float32 scale factors into ue8m0.
        use_psum_layout: must be true; selects the partial-sum output layout path.
        ensure_zero_padding: retained for compatibility; output padding is always zero.
        expected_m_for_psum_layout: optional expected per-group M used to size the layout.
    """
    ...
