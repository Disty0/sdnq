import os
import math

import torch
from torch.library import triton_op, wrap_triton

import triton
import triton.language as tl

from ..common import logger, torch_backend, inference_context, is_rdna3_and_older
from ..utils import get_cache_sizes, get_warp_props, get_num_warps


USE_FP16_ACCUM = bool(os.environ.get("SDNQ_TRITON_MM_USE_FP16_ACCUM", "0").lower() not in {"0", "false", "no"})
USE_TENSOR_DESCRIPTORS = bool(os.environ.get("SDNQ_TRITON_MM_USE_TENSOR_DESCRIPTORS", "1").lower() not in {"0", "false", "no"})
SDNQ_DEBUG_TRITON_AUTOTUNE = bool(os.environ.get("SDNQ_DEBUG_TRITON_AUTOTUNE", "0").lower() not in {"0", "false", "no"})

block_size_divisor = int(os.environ.get("SDNQ_TRITON_MM_BLOCK_SIZE_DIVISOR", "1024"))
block_size_threshold = int(os.environ.get("SDNQ_TRITON_MM_BLOCK_SIZE_THRESHOLD", "4096"))


autotune_configs = [
    triton.Config({"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "BLOCK_SIZE_K": BK, "GROUP_SIZE_M": GM}, num_warps=get_num_warps(max(BM, BN, BK)), num_stages=s)
    for BM in [int(BM) for BM in os.environ.get("SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST", "64,128,256").replace(" ","").split(",")]
    for BN in [int(BN) for BN in os.environ.get("SDNQ_TRITON_MM_BLOCK_SIZE_N_LIST", "64,128,256").replace(" ","").split(",")]
    for BK in [int(BK) for BK in os.environ.get("SDNQ_TRITON_MM_BLOCK_SIZE_K_LIST", "32,64").replace(" ","").split(",")]
    for GM in [int(GM) for GM in os.environ.get("SDNQ_TRITON_MM_GROUP_SIZE_M_LIST", "8").replace(" ","").split(",")]
    for s in [int(s) for s in os.environ.get("SDNQ_TRITON_MM_NUM_STAGES_LIST", "4" if torch_backend == "cuda" else "2").replace(" ","").split(",")]
]

if len(autotune_configs) == 1:
    # num_warps calculations are in the benchmark pruning
    # we need at least 2 configs for it to trigger
    is_single_config = True
    autotune_configs.append(autotune_configs[0])
else:
    is_single_config = False

small_autotune_configs = [
    triton.Config({"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "BLOCK_SIZE_K": BK, "GROUP_SIZE_M": GM}, num_warps=get_num_warps(max(BM, BN, BK)), num_stages=s)
    for BM in [32,64,128] for BN in [32,64,128] for BK in [16,32,64] for GM in [4,] for s in ([4,] if torch_backend == "cuda" else [2,])
]


def prune_configs(configs: list[triton.Config], named_args: dict, from_small: bool = False, **kwargs): # pylint: disable=unused-argument
    device = named_args["a_ptr"].device
    if (
        not is_rdna3_and_older and device.type in {"xpu", "cuda"}
        and named_args["a_ptr"].dtype in {torch.int8, torch.float8_e4m3fn, torch.float8_e5m2}
    ):
        min_32_block = True
        pruned_configs = [conf for conf in configs if (conf.kwargs["BLOCK_SIZE_M"] >= 32 and conf.kwargs["BLOCK_SIZE_N"] >= 32 and conf.kwargs["BLOCK_SIZE_K"] >= 32)]
        if pruned_configs:
            configs = pruned_configs
    else:
        min_32_block = False

    pruned_configs = [
        conf for conf in configs if (
            conf.kwargs["BLOCK_SIZE_M"] <= max(named_args["M"], 32 if from_small else 64)
            and conf.kwargs["BLOCK_SIZE_N"] <= max(named_args["N"], 32 if from_small else 64)
            and conf.kwargs["BLOCK_SIZE_K"] <= max(named_args["K"], 16 if (from_small and not min_32_block) else 32)
        )
    ]
    if pruned_configs:
        configs = pruned_configs

    if from_small:
        updated_configs = []
    warp_props = get_warp_props(device)
    cache_size, smem_size = get_cache_sizes(device)
    if SDNQ_DEBUG_TRITON_AUTOTUNE:
        logger.debug(f"SDNQ Triton MM: Detected device={device} cache_size={cache_size} smem_size={smem_size} warp_props={warp_props}")

    pruned_configs = []
    for config in configs:
        block_size_m = config.kwargs["BLOCK_SIZE_M"]
        block_size_n = config.kwargs["BLOCK_SIZE_N"]
        block_size_k = config.kwargs["BLOCK_SIZE_K"]
        group_size_m = config.kwargs["GROUP_SIZE_M"]

        a_ptr_size = block_size_m * block_size_k * named_args["a_ptr"].element_size()
        b_ptr_size = block_size_n * block_size_k * named_args["b_ptr"].element_size()
        c_ptr_size = block_size_m * block_size_n * named_args["c_ptr"].element_size()
        accumulator_size = block_size_m * block_size_n * 4

        smem_req = (a_ptr_size + b_ptr_size) * config.num_stages

        cache_req = group_size_m * block_size_m * block_size_k * named_args["a_ptr"].element_size()
        cache_req = ((cache_req + b_ptr_size) * config.num_stages) + (c_ptr_size * group_size_m)
        if named_args.get("scale_a_ptr") is not None:
            if named_args.get("scale_a_is_tensorwise", 0):
                cache_req += named_args["scale_a_ptr"].element_size()
            else:
                cache_req += group_size_m * block_size_m * named_args["scale_a_ptr"].element_size()
        if named_args.get("scale_b_ptr") is not None:
            if named_args.get("scale_b_is_tensorwise", 0):
                cache_req += named_args["scale_b_ptr"].element_size()
            else:
                cache_req += block_size_n * named_args["scale_b_ptr"].element_size()
        if named_args.get("bias_ptr") is not None:
            if named_args["bias_ndim"] == 1:
                cache_req += block_size_n * named_args["bias_ptr"].element_size()
            else:
                cache_req += group_size_m * block_size_m * block_size_n * named_args["bias_ptr"].element_size()

        register_req = a_ptr_size + b_ptr_size
        if named_args["use_fp16_accum"] and named_args["a_ptr"].dtype == torch.float16:
            register_req += accumulator_size // 2
            register_req += max((block_size_m * block_size_k * 4), (block_size_n * block_size_k * 4))
        else:
            register_req += accumulator_size

        if named_args.get("scale_a_ptr") is not None:
            if named_args.get("scale_a_is_tensorwise", 0):
                scale_a_size = 4
            else:
                scale_a_size = block_size_m * 4
        else:
            scale_a_size = 0
        if named_args.get("scale_b_ptr") is not None:
            if named_args.get("scale_b_is_tensorwise", 0):
                scale_b_size = 4
            else:
                scale_b_size = block_size_n * 4
        else:
            scale_b_size = 0
        if named_args.get("bias_ptr") is not None:
            if named_args["bias_ndim"] == 1:
                bias_size = block_size_n * 4
            else:
                bias_size = accumulator_size
        else:
            bias_size = 0

        final_register_req = accumulator_size + max(scale_a_size, scale_b_size, bias_size)
        register_req = math.ceil(max(register_req, final_register_req) / 4) # 32 bit

        num_warps, do_prune = get_num_warps(max(block_size_m, block_size_n, block_size_k), register_req=register_req, warp_props=warp_props, device=device, return_prune=True)
        new_config = triton.Config(dict(config.kwargs), num_warps=num_warps, num_stages=config.num_stages)

        if not do_prune and (cache_req <= cache_size or cache_size == 0) and (smem_req <= smem_size or smem_size == 0):
            pruned_configs.append(new_config)
        else:
            if from_small:
                updated_configs.append(new_config)
            elif is_single_config:
                pruned_configs.append(new_config)
            if SDNQ_DEBUG_TRITON_AUTOTUNE:
                logger.debug(f"SDNQ Triton MM: Pruned config cache_req={cache_req} smem_req={smem_req} register_req={register_req} config=({new_config.kwargs} num_warps={new_config.num_warps} num_stages={new_config.num_stages})")

    if pruned_configs:
        configs = pruned_configs
    elif from_small:
        configs = updated_configs
    else:
        if SDNQ_DEBUG_TRITON_AUTOTUNE:
            logger.debug("SDNQ Triton MM: No configs fit in cache/smem, trying small configs.")
        return prune_configs(small_autotune_configs, named_args, from_small=True, **kwargs)

    if not from_small and is_single_config and len(configs) > 1:
        configs = [configs[0]]
    return configs


@triton.autotune(
    configs=autotune_configs,
    key=[
        "bias_ndim",
        "b_is_contiguous",
        "scale_a_is_tensorwise",
        "scale_b_is_tensorwise",
        "use_fp16_accum",
        "use_tensor_descriptors",
        "M_AT", "N_AT", "K_AT",
        "a_dtype", "out_dtype",
        "block_size_divisor_at",
        "block_size_threshold_at",
    ],
    prune_configs_by={"early_config_prune": prune_configs},
    cache_results=True,
)
@triton.jit
def sdnq_scaled_mm_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    scale_a_ptr, scale_b_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    bias_ndim: tl.constexpr,
    b_is_contiguous: tl.constexpr,
    scale_a_is_tensorwise: tl.constexpr,
    scale_b_is_tensorwise: tl.constexpr,
    use_fp16_accum: tl.constexpr,
    use_tensor_descriptors: tl.constexpr,
    a_dtype: tl.constexpr, # pylint: disable=unused-argument
    out_dtype: tl.constexpr, # pylint: disable=unused-argument
    M_AT: tl.constexpr, # pylint: disable=unused-argument
    N_AT: tl.constexpr, # pylint: disable=unused-argument
    K_AT: tl.constexpr, # pylint: disable=unused-argument
    block_size_divisor_at: tl.constexpr, # pylint: disable=unused-argument
    block_size_threshold_at: tl.constexpr, # pylint: disable=unused-argument
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
) -> None:
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    off_m = pid_m * BLOCK_SIZE_M
    off_n = pid_n * BLOCK_SIZE_N

    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(off_m >= 0)
    tl.assume(off_n >= 0)
    tl.assume(BLOCK_SIZE_M > 0)
    tl.assume(BLOCK_SIZE_N > 0)
    tl.assume(BLOCK_SIZE_K > 0)
    tl.assume(GROUP_SIZE_M > 0)
    tl.assume(bias_ndim >= 0 and bias_ndim <= 2) # pylint: disable=consider-using-in
    tl.assume(b_is_contiguous == 0 or b_is_contiguous == 1) # pylint: disable=consider-using-in
    tl.assume(scale_a_is_tensorwise == 0 or scale_a_is_tensorwise == 1 or scale_a_is_tensorwise == -1) # pylint: disable=consider-using-in
    tl.assume(scale_b_is_tensorwise == 0 or scale_b_is_tensorwise == 1 or scale_b_is_tensorwise == -1) # pylint: disable=consider-using-in
    tl.assume(use_fp16_accum == 0 or use_fp16_accum == 1) # pylint: disable=consider-using-in
    tl.assume(use_tensor_descriptors == 0 or use_tensor_descriptors == 1) # pylint: disable=consider-using-in

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_cm = off_m + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = off_n + tl.arange(0, BLOCK_SIZE_N)
    offs_m = offs_cm % M
    offs_n = offs_cn % N

    if use_tensor_descriptors:
        a_desc = tl.make_tensor_descriptor(base=a_ptr, shape=(M, K), strides=(K, 1), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K))
    else:
        a_other = 0 if a_ptr.type.element_ty == tl.int8 else 0.0
        a_ptrs = a_ptr + (offs_m[:, None] * K + offs_k[None, :])

    if b_is_contiguous and use_tensor_descriptors:
        b_desc = tl.make_tensor_descriptor(base=b_ptr, shape=(K, N), strides=(N, 1), block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N))
    else:
        b_other = 0 if b_ptr.type.element_ty == tl.int8 else 0.0
        if b_is_contiguous:
            b_ptrs = b_ptr + (offs_k[:, None] * N + offs_n[None, :])
        else:
            b_ptrs = b_ptr + (offs_k[:, None] + offs_n[None, :] * K)

    if use_fp16_accum and a_ptr.type.element_ty == tl.float16:
        fp16_scale = 65536.0 * K
        in_scale = 1.0 / (65536.0 * K)**0.5
        accumulator_dtype = tl.float16
    else:
        accumulator_dtype = tl.int32 if a_ptr.type.element_ty == tl.int8 else tl.float32

    off_k = 0
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=accumulator_dtype)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if use_tensor_descriptors:
            a = a_desc.load([off_m, off_k])
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - off_k, other=a_other)
            a_ptrs += BLOCK_SIZE_K
        if b_is_contiguous and use_tensor_descriptors:
            b = b_desc.load([off_k, off_n])
        else:
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - off_k, other=b_other)
            if b_is_contiguous:
                b_ptrs += BLOCK_SIZE_K * N
            else:
                b_ptrs += BLOCK_SIZE_K
        if use_fp16_accum and a_ptr.type.element_ty == tl.float16:
            a = tl.mul(a.to(tl.float32), in_scale).to(tl.float16)
            b = tl.mul(b.to(tl.float32), in_scale).to(tl.float16)
        accumulator = tl.dot(a, b, accumulator, out_dtype=accumulator_dtype)
        off_k += BLOCK_SIZE_K

    accumulator = accumulator.to(tl.float32)
    if use_fp16_accum and a_ptr.type.element_ty == tl.float16:
        accumulator *= fp16_scale

    if scale_a_ptr is not None:
        if scale_a_is_tensorwise:
            scale_a = tl.load(scale_a_ptr).to(tl.float32)
        else:
            if use_tensor_descriptors:
                scale_a_desc = tl.make_tensor_descriptor(base=scale_a_ptr, shape=(M,), strides=(1,), block_shape=(BLOCK_SIZE_M,))
                scale_a = scale_a_desc.load([off_m])[:, None].to(tl.float32)
            else:
                scale_a = tl.load(scale_a_ptr + offs_cm[:, None], mask=offs_cm[:, None] < M, other=0.0).to(tl.float32)
        accumulator *= scale_a

    if scale_b_ptr is not None:
        if scale_b_is_tensorwise:
            scale_b = tl.load(scale_b_ptr).to(tl.float32)
        else:
            if use_tensor_descriptors:
                scale_b_desc = tl.make_tensor_descriptor(base=scale_b_ptr, shape=(N,), strides=(1,), block_shape=(BLOCK_SIZE_N,))
                scale_b = scale_b_desc.load([off_n])[None, :].to(tl.float32)
            else:
                scale_b = tl.load(scale_b_ptr + offs_cn[None, :], mask=offs_cn[None, :] < N, other=0.0).to(tl.float32)
        accumulator *= scale_b

    if bias_ndim == 1:
        if use_tensor_descriptors:
            bias_desc = tl.make_tensor_descriptor(base=bias_ptr, shape=(N,), strides=(1,), block_shape=(BLOCK_SIZE_N,))
            bias = bias_desc.load([off_n])[None, :].to(tl.float32)
        else:
            bias = tl.load(bias_ptr + offs_cn[None, :], mask=offs_cn[None, :] < N, other=0.0).to(tl.float32)
        accumulator += bias
    elif bias_ndim == 2:
        if use_tensor_descriptors:
            bias_desc = tl.make_tensor_descriptor(base=bias_ptr, shape=(M, N), strides=(N, 1), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N))
            bias = bias_desc.load([off_m, off_n]).to(tl.float32)
        else:
            bias = tl.load(bias_ptr + (offs_cm[:, None] * N + offs_cn[None, :]), mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N), other=0.0).to(tl.float32)
        accumulator += bias

    accumulator = accumulator.to(c_ptr.type.element_ty)
    if use_tensor_descriptors:
        c_desc = tl.make_tensor_descriptor(base=c_ptr, shape=(M, N), strides=(N, 1), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N))
        c_desc.store([off_m, off_n], accumulator)
    else:
        tl.store(c_ptr + (offs_cm[:, None] * N + offs_cn[None, :]), accumulator, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


@triton_op("sdnq::scaled_mm", mutates_args={})
@inference_context()
def sdnq_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    M, K = a.shape
    K, N = b.shape
    assert (
        a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    ), "Matrix A must be a 2D tensor with shape (M, K) and Matrix B must be a 2D tensor with shape (K, N)"
    assert (
        scale_a is None or (scale_a.numel() == 1) or (scale_a.ndim == 1 and scale_a.shape[0] == M) or (scale_a.ndim == 2 and scale_a.shape[0] == M and scale_a.shape[1] == 1)
    ), "scale_a must be either a scalar tensor, a 1D tensor with shape (M,) or a 2D tensor with shape (M, 1)"
    assert (
        scale_b is None or (scale_b.numel() == 1) or (scale_b.ndim == 1 and scale_b.shape[0] == N) or (scale_b.ndim == 2 and scale_b.shape[0] == 1 and scale_b.shape[1] == N)
    ), "scale_b must be either a scalar tensor, a 1D tensor with shape (N,) or a 2D tensor with shape (1, N)"
    assert (
        bias is None or (bias.ndim == 1 and bias.shape[0] == N) or (bias.ndim == 2 and bias.shape[0] == M and bias.shape[1] == N)
    ), "Bias must be either a 1D tensor with shape (N,) or a 2D tensor with shape (M, N)"

    a = a.contiguous()
    if scale_a is not None:
        scale_a = scale_a.contiguous()
    if scale_b is not None:
        scale_b = scale_b.contiguous()
    if bias is not None:
        bias = bias.contiguous()

    if out_dtype is None:
        if scale_a is not None or scale_b is not None or bias is not None:
            out_dtype = torch.float32
        elif a.dtype == torch.int8:
            out_dtype = torch.int32
        else:
            out_dtype = torch.float32
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]), )
    wrap_triton(sdnq_scaled_mm_kernel)[grid](
        a, b, c, bias, scale_a, scale_b, M, N, K,
        (0 if bias is None else bias.ndim),
        (1 if b.is_contiguous() else 0),
        (-1 if scale_a is None else 1 if scale_a.numel() == 1 else 0),
        (-1 if scale_b is None else 1 if scale_b.numel() == 1 else 0),
        (1 if USE_FP16_ACCUM else 0),
        (1 if USE_TENSOR_DESCRIPTORS else 0),
        str(a.dtype), str(c.dtype),
        (math.ceil(M / block_size_divisor) if M <= block_size_threshold else -1),
        (math.ceil(N / block_size_divisor) if N <= block_size_threshold else -1),
        (math.ceil(K / block_size_divisor) if K <= block_size_threshold else -1),
        block_size_divisor, block_size_threshold,
    )
    return c
