import os
import math

import torch
from torch.library import triton_op, wrap_triton

import triton
import triton.language as tl

from ..common import logger, torch_backend, compile_func, inference_context, is_rdna3_and_older
from ..quant_utils import quantize_int_mm, quantize_fp_mm, get_hadamard, get_hadamard_group_size, rotate_hadamard, rotate_hadamard_compiled
from ..utils import check_tma_alignment, get_warp_props, get_num_warps, get_cache_sizes, next_power_of_2


SDNQ_DEBUG_TRITON_AUTOTUNE = bool(os.environ.get("SDNQ_DEBUG_TRITON_AUTOTUNE", "0").lower() not in {"0", "false", "no"})

block_count_chunk = 4 # int32 entries per descriptor load of the block counts, 16 bytes
block_index_chunk = 16 # int32 entries per descriptor load of the block index lists, 64 bytes
block_size_divisor = int(os.environ.get("SDNQ_TRITON_ATTEN_BLOCK_SIZE_DIVISOR", "1024"))
block_size_threshold = int(os.environ.get("SDNQ_TRITON_ATTEN_BLOCK_SIZE_THRESHOLD", "4096"))


autotune_configs = [
    triton.Config({"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "GROUP_SIZE_M": GM}, num_warps=get_num_warps(max(BM, BN)), num_stages=s)
    for BM in [int(BM) for BM in os.environ.get("SDNQ_TRITON_ATTEN_BLOCK_SIZE_M_LIST", "32,64,128,256").replace(" ","").split(",")]
    for BN in [int(BN) for BN in os.environ.get("SDNQ_TRITON_ATTEN_BLOCK_SIZE_N_LIST", "16,32,64").replace(" ","").split(",")]
    for GM in [int(GM) for GM in os.environ.get("SDNQ_TRITON_ATTEN_GROUP_SIZE_M_LIST", "32").replace(" ","").split(",")]
    for s in [int(s) for s in os.environ.get("SDNQ_TRITON_ATTEN_NUM_STAGES_LIST", "2,4" if torch_backend == "cuda" else "1,2").replace(" ","").split(",")]
]

if len(autotune_configs) == 1:
    # num_warps calculations are in the benchmark pruning
    # we need at least 2 configs for it to trigger
    is_single_config = True
    autotune_configs.append(autotune_configs[0])
else:
    is_single_config = False

small_autotune_configs = [
    triton.Config({"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "GROUP_SIZE_M": GM}, num_warps=get_num_warps(max(BM, BN)), num_stages=s)
    for BM in [16,32,64,128] for BN in [16,32,64] for GM in ([16,] if torch_backend in {"ipex", "xpu"} else [8,]) for s in ([2,4] if torch_backend == "cuda" else [1,2])
]


def prune_configs(configs: list[triton.Config], named_args: dict, from_small: bool = False, **kwargs): # pylint: disable=unused-argument
    device = named_args["q_ptr"].device
    is_dq_backward = bool(named_args.get("dq_ptr") is not None)
    is_dkv_backward = bool(named_args.get("dk_ptr") is not None or named_args.get("dv_ptr") is not None)
    is_dkv_backward_without_dk = bool(is_dkv_backward and named_args.get("dk_ptr") is None)
    if (
        not is_rdna3_and_older and device.type in {"xpu", "cuda"}
        and (
            named_args["q_ptr"].dtype in {torch.int8, torch.float8_e4m3fn, torch.float8_e5m2}
            or named_args["v_ptr"].dtype in {torch.int8, torch.float8_e4m3fn, torch.float8_e5m2}
        )
    ):
        min_32_block = True
        pruned_configs = [conf for conf in configs if (conf.kwargs["BLOCK_SIZE_M"] >= 32 and conf.kwargs["BLOCK_SIZE_N"] >= 32)]
        if pruned_configs:
            configs = pruned_configs
    else:
        min_32_block = False

    pruned_configs = [
        conf for conf in configs if (
            conf.kwargs["BLOCK_SIZE_M"] <= max(named_args["QN"], 16 if (from_small and not min_32_block) else 32)
            and conf.kwargs["BLOCK_SIZE_N"] <= max(named_args["KN"], 32 if min_32_block else 16)
            and (is_dkv_backward or (named_args["is_causal"] == 0 and named_args.get("mask_ptr") is None) or conf.kwargs["BLOCK_SIZE_M"] >= conf.kwargs["BLOCK_SIZE_N"])
        )
    ]
    if pruned_configs:
        configs = pruned_configs

    if from_small:
        updated_configs = []
    warp_props = get_warp_props(device)
    cache_size, smem_size = get_cache_sizes(device)
    if SDNQ_DEBUG_TRITON_AUTOTUNE:
        logger.debug(f"SDNQ Triton Atten: Detected device={device} cache_size={cache_size} smem_size={smem_size} warp_props={warp_props}")

    pruned_configs = []
    for config in configs:
        block_size_m = config.kwargs["BLOCK_SIZE_M"]
        block_size_n = config.kwargs["BLOCK_SIZE_N"]
        group_size_m = config.kwargs["GROUP_SIZE_M"]

        qhd = next_power_of_2(named_args["QHD"])
        khd = next_power_of_2(named_args["KHD"])
        vhd = next_power_of_2(named_args["VHD"])

        smem_M = block_size_m * qhd * named_args["q_ptr"].element_size()
        if named_args.get("do_ptr") is not None:
            smem_M += block_size_m * vhd * named_args["do_ptr"].element_size()
        if named_args.get("q_scale_ptr") is not None:
            smem_M += block_size_m * named_args["q_scale_ptr"].element_size()
        if named_args.get("do_scale_ptr") is not None:
            smem_M += block_size_m * named_args["do_scale_ptr"].element_size()
        if not is_dkv_backward and named_args.get("block_count_ptr") is not None:
            smem_M += block_count_chunk * named_args["block_count_ptr"].element_size()
        if is_dkv_backward and named_args.get("block_index_ptr") is not None:
            smem_M += block_index_chunk * named_args["block_index_ptr"].element_size()
        if named_args.get("delta_ptr") is not None:
            smem_M += block_size_m * named_args["delta_ptr"].element_size()
        if named_args.get("lse_ptr") is not None and (named_args.get("save_lse", 0) or (is_dq_backward or is_dkv_backward)):
            smem_M += block_size_m * named_args["lse_ptr"].element_size()

        cache_M = smem_M
        if named_args.get("out_ptr") is not None:
            cache_M += block_size_m * vhd * named_args["out_ptr"].element_size()
        if named_args.get("dq_ptr") is not None:
            cache_M += block_size_m * qhd * named_args["dq_ptr"].element_size()

        smem_N = block_size_n * khd * named_args["k_ptr"].element_size()
        if not is_dkv_backward_without_dk:
            smem_N += block_size_n * vhd * named_args["v_ptr"].element_size()
        if is_dkv_backward and named_args.get("block_count_ptr") is not None:
            smem_N += block_count_chunk * named_args["block_count_ptr"].element_size()
        if not is_dkv_backward and named_args.get("block_index_ptr") is not None:
            smem_N += block_index_chunk * named_args["block_index_ptr"].element_size()
        if named_args.get("k_scale_ptr") is not None:
            smem_N += block_size_n * named_args["k_scale_ptr"].element_size()
        if not is_dkv_backward_without_dk and named_args.get("v_scale_ptr") is not None:
            smem_N += block_size_n * named_args["v_scale_ptr"].element_size()

        cache_N = smem_N
        if named_args.get("dk_ptr") is not None:
            cache_N += block_size_n * khd * named_args["dk_ptr"].element_size()
        if named_args.get("dv_ptr") is not None:
            cache_N += block_size_n * vhd * named_args["dv_ptr"].element_size()

        if named_args.get("mask_ptr") is not None:
            size_MN = block_size_m * block_size_n * named_args["mask_ptr"].element_size()
        else:
            size_MN = 0
        smem_MN = size_MN
        cache_MN = size_MN

        if is_dkv_backward:
            smem_req = smem_N + ((smem_M + smem_MN) * config.num_stages)
            cache_req = (cache_N * group_size_m) + ((cache_M + cache_MN) * config.num_stages)
        else:
            smem_req = smem_M + ((smem_N + smem_MN) * config.num_stages)
            cache_req = (cache_M * group_size_m) + ((cache_N + cache_MN) * config.num_stages)

        q_register = block_size_m * qhd * named_args["q_ptr"].element_size()
        k_register = block_size_n * khd * named_args["k_ptr"].element_size()
        if not is_dkv_backward_without_dk:
            v_register = block_size_n * vhd * named_args["v_ptr"].element_size()
        else:
            v_register = 0
        qk_register = block_size_m * block_size_n * 4

        register_req = q_register + qk_register
        if named_args.get("out_ptr") is not None:
            register_req += block_size_m * vhd * 4
        if named_args.get("dq_ptr") is not None:
            register_req += block_size_m * qhd * 4
        if named_args.get("dk_ptr") is not None:
            register_req += block_size_n * khd * 4
        if named_args.get("dv_ptr") is not None:
            register_req += block_size_n * vhd * 4
        if named_args.get("do_ptr") is not None:
            register_req += block_size_m * vhd * named_args["do_ptr"].element_size()
        if named_args.get("do_scale_ptr") is not None:
            register_req += block_size_m * 4
        if named_args.get("q_scale_ptr") is not None:
            q_scale_register = block_size_m * 4
            if is_dkv_backward:
                register_req += max(q_scale_register, (block_size_n * 4)) # ds_scale
            else:
                register_req += q_scale_register

        if is_dkv_backward:
            if named_args.get("delta_ptr") is not None or named_args.get("lse_ptr") is not None:
                register_req += block_size_m * 4
        else:
            if named_args.get("lse_ptr") is not None:
                register_req += block_size_m * 4
            if named_args.get("delta_ptr") is not None:
                register_req += block_size_m * 4

        if named_args.get("k_scale_ptr") is not None:
            if is_dq_backward:
                k_scale_register = max((block_size_n * 4), (block_size_m * 4)) # ds_scale
            else:
                k_scale_register = block_size_n * 4
        else:
            k_scale_register = 0
        if not is_dkv_backward_without_dk and named_args.get("v_scale_ptr") is not None:
            # v_scale, p_scale
            if is_dkv_backward:
                v_scale_register = 2 * (block_size_n * 4)
            else:
                v_scale_register = max((block_size_n * 4), (block_size_m * 4))
        else:
            v_scale_register = 0

        if named_args.get("mask_ptr") is not None:
            if named_args["mask_ptr"].is_floating_point():
                mask_register = block_size_m * block_size_n * 4
            else:
                mask_register = block_size_m * block_size_n
        else:
            mask_register = 0

        if is_dkv_backward or is_dq_backward:
            register_req += k_register + v_register + k_scale_register + v_scale_register
            register_req += max(mask_register, qk_register) # ds
        else:
            register_req += 2 * block_size_m * 4 # m_i, l_i
            register_req += max(k_register, v_register) + max(k_scale_register, v_scale_register)
            register_req += max(mask_register, (2 * block_size_m * 4)) # alpha / qk_max, m_ij / p_sum
        register_req = math.ceil(register_req / 4) # 32 bit

        num_warps, do_prune = get_num_warps(max(block_size_m, block_size_n), register_req=register_req, warp_props=warp_props, device=device, return_prune=True)
        new_config = triton.Config(dict(config.kwargs), num_warps=num_warps, num_stages=config.num_stages)

        if not do_prune and (cache_req <= cache_size or cache_size == 0) and (smem_req <= smem_size or smem_size == 0):
            pruned_configs.append(new_config)
        else:
            if from_small:
                updated_configs.append(new_config)
            elif is_single_config:
                pruned_configs.append(new_config)
            if SDNQ_DEBUG_TRITON_AUTOTUNE:
                logger.debug(f"SDNQ Triton Atten: Pruned config cache_req={cache_req} smem_req={smem_req} register_req={register_req} config=({new_config.kwargs} num_warps={new_config.num_warps} num_stages={new_config.num_stages})")

    if pruned_configs:
        configs = pruned_configs
    elif from_small:
        configs = updated_configs
    else:
        if SDNQ_DEBUG_TRITON_AUTOTUNE:
            logger.debug("SDNQ Triton Atten: No configs fit in cache/smem/registers, trying small configs.")
        return prune_configs(small_autotune_configs, named_args, from_small=True, **kwargs)

    if named_args.get("do_block_mask"):
        pruned_configs = [conf for conf in configs if (named_args["BLOCK_MASK_M"] % conf.kwargs["BLOCK_SIZE_M"] == 0 and named_args["BLOCK_MASK_N"] % conf.kwargs["BLOCK_SIZE_N"] == 0)]
        if pruned_configs:
            configs = pruned_configs
        else:
            raise ValueError(f"SDNQ Triton Atten: no autotune config nests the {named_args['BLOCK_MASK_M']}x{named_args['BLOCK_MASK_N']} block mask, check SDNQ_TRITON_ATTEN_BLOCK_SIZE_M_LIST and SDNQ_TRITON_ATTEN_BLOCK_SIZE_N_LIST")

    if not from_small and is_single_config and len(configs) > 1:
        configs = [configs[0]]
    return configs


@triton.autotune(
    configs=autotune_configs,
    key=[
        "is_causal",
        "do_mask",
        "do_block_mask",
        "save_lse",
        "use_fp16_accum",
        "use_tensor_descriptors",
        "use_tensor_descriptors_for_scales",
        "use_tensor_descriptors_for_masks",
        "QZ", "QH", "QN_AT", "QHD",
        "KZ", "KH", "KN_AT", "KHD",
        "VZ", "VH", "VN_AT", "VHD",
        "qk_is_quantized",
        "pv_is_quantized",
        "q_dtype", "v_dtype",
        "out_dtype", "mask_dtype",
        "block_size_divisor_at",
        "block_size_threshold_at",
        "q_is_contiguous",
        "k_is_contiguous",
        "v_is_contiguous",
        "BLOCK_MASK_M", "BLOCK_MASK_N",
    ],
    prune_configs_by={"early_config_prune": prune_configs},
    cache_results=True,
)
@triton.jit
def sdnq_attn_kernel(
    q_ptr, k_ptr, v_ptr,
    q_scale_ptr, k_scale_ptr, v_scale_ptr,
    out_ptr, lse_ptr, mask_ptr,
    block_count_ptr, block_index_ptr, sm_scale,
    is_causal: tl.constexpr,
    do_mask: tl.constexpr,
    do_block_mask: tl.constexpr,
    save_lse: tl.constexpr,
    use_fp16_accum: tl.constexpr,
    use_tensor_descriptors: tl.constexpr,
    use_tensor_descriptors_for_scales: tl.constexpr,
    use_tensor_descriptors_for_masks: tl.constexpr,
    QZ: tl.constexpr, QH: tl.constexpr, QN: tl.constexpr, QHD: tl.constexpr,
    KZ: tl.constexpr, KH: tl.constexpr, KN: tl.constexpr, KHD: tl.constexpr,
    VZ: tl.constexpr, VH: tl.constexpr, VN: tl.constexpr, VHD: tl.constexpr,
    MZ: tl.constexpr, MH: tl.constexpr, MQN: tl.constexpr, MKN: tl.constexpr,
    stride_qz: tl.constexpr, stride_qh: tl.constexpr, stride_qn: tl.constexpr, stride_qhd: tl.constexpr,
    stride_kz: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_khd: tl.constexpr,
    stride_vz: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vhd: tl.constexpr,
    BLOCK_MASK_M: tl.constexpr,
    BLOCK_MASK_N: tl.constexpr,
    BLOCK_COUNT_CHUNK: tl.constexpr,
    BLOCK_INDEX_CHUNK: tl.constexpr,
    BZ: tl.constexpr, BH: tl.constexpr,
    qk_is_quantized: tl.constexpr,
    pv_is_quantized: tl.constexpr,
    q_dtype: tl.constexpr, # pylint: disable=unused-argument
    v_dtype: tl.constexpr, # pylint: disable=unused-argument
    out_dtype: tl.constexpr, # pylint: disable=unused-argument
    mask_dtype: tl.constexpr, # pylint: disable=unused-argument
    QN_AT: tl.constexpr, # pylint: disable=unused-argument
    KN_AT: tl.constexpr, # pylint: disable=unused-argument
    VN_AT: tl.constexpr, # pylint: disable=unused-argument
    block_size_divisor_at: tl.constexpr, # pylint: disable=unused-argument
    block_size_threshold_at: tl.constexpr, # pylint: disable=unused-argument
    q_is_contiguous: tl.constexpr, # pylint: disable=unused-argument
    k_is_contiguous: tl.constexpr, # pylint: disable=unused-argument
    v_is_contiguous: tl.constexpr, # pylint: disable=unused-argument
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    off_z = tl.program_id(1)

    grid_m = tl.cdiv(QN, BLOCK_SIZE_M)
    num_pid_in_group = GROUP_SIZE_M * QH
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = grid_m - first_pid_m
    group_size_m = min(group_size_m, GROUP_SIZE_M)
    start_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    off_h = (pid % num_pid_in_group) // group_size_m

    tl.assume(QZ > 0)
    tl.assume(QH > 0)
    tl.assume(QN > 0)
    tl.assume(QHD > 0)
    tl.assume(KZ > 0)
    tl.assume(KH > 0)
    tl.assume(KN > 0)
    tl.assume(KHD > 0)
    tl.assume(VZ > 0)
    tl.assume(VH > 0)
    tl.assume(VN > 0)
    tl.assume(VHD > 0)
    tl.assume(MZ >= 0)
    tl.assume(MH >= 0)
    tl.assume(MQN >= 0)
    tl.assume(MKN >= 0)
    tl.assume(BLOCK_MASK_M >= 0)
    tl.assume(BLOCK_MASK_N >= 0)
    tl.assume(BLOCK_COUNT_CHUNK > 0)
    tl.assume(BLOCK_INDEX_CHUNK > 0)
    tl.assume(BZ >= 0)
    tl.assume(BH >= 0)
    tl.assume(pid >= 0)
    tl.assume(off_h >= 0)
    tl.assume(off_z >= 0)
    tl.assume(start_m >= 0)
    tl.assume(BLOCK_SIZE_M > 0)
    tl.assume(BLOCK_SIZE_N > 0)
    tl.assume(GROUP_SIZE_M > 0)
    tl.assume(is_causal == 0 or is_causal == 1) # pylint: disable=consider-using-in
    tl.assume(do_mask == 0 or do_mask == 1) # pylint: disable=consider-using-in
    tl.assume(do_block_mask == 0 or do_block_mask == 1) # pylint: disable=consider-using-in
    tl.assume(save_lse == 0 or save_lse == 1) # pylint: disable=consider-using-in
    tl.assume(use_fp16_accum == 0 or use_fp16_accum == 1) # pylint: disable=consider-using-in
    tl.assume(use_tensor_descriptors == 0 or use_tensor_descriptors == 1) # pylint: disable=consider-using-in
    tl.assume(use_tensor_descriptors_for_scales == 0 or use_tensor_descriptors_for_scales == 1) # pylint: disable=consider-using-in
    tl.assume(use_tensor_descriptors_for_masks == 0 or use_tensor_descriptors_for_masks == 1) # pylint: disable=consider-using-in
    tl.assume(qk_is_quantized == 0 or qk_is_quantized == 1) # pylint: disable=consider-using-in
    tl.assume(pv_is_quantized == 0 or pv_is_quantized == 1) # pylint: disable=consider-using-in

    sm_scale = sm_scale.to(tl.float32)
    log2_sm_scale = sm_scale * 1.4426950408889634
    start_m_block = start_m * BLOCK_SIZE_M
    offs_m = start_m_block + tl.arange(0, BLOCK_SIZE_M)
    blocks_n = tl.arange(0, BLOCK_SIZE_N)

    off_h_64 = off_h.to(tl.int64)
    off_z_64 = off_z.to(tl.int64)
    offset_q = off_z_64 * (QN * QH) + off_h_64 * QN
    offset_k = off_z_64 * (KN * KH) + ((off_h_64 * KH) // QH) * KN
    offset_v = off_z_64 * (VN * VH) + ((off_h_64 * VH) // QH) * VN
    offset_q_ptr = off_z_64 * stride_qz + off_h_64 * stride_qh
    offset_k_ptr = off_z_64 * stride_kz + ((off_h_64 * KH) // QH) * stride_kh
    offset_v_ptr = off_z_64 * stride_vz + ((off_h_64 * VH) // QH) * stride_vh

    if do_block_mask:
        # a ragged last mask block puts whole sub tiles past KN, which the tail rule has to cover even when the tile divides KN
        do_k_mask = (KN % BLOCK_SIZE_N != 0) or (KN % BLOCK_MASK_N != 0)
    else:
        do_k_mask = KN % BLOCK_SIZE_N != 0

    if use_tensor_descriptors:
        q_desc = tl.make_tensor_descriptor(q_ptr + offset_q_ptr, shape=[QN, QHD], strides=[stride_qn, stride_qhd], block_shape=[BLOCK_SIZE_M, triton.next_power_of_2(QHD)])
        k_desc = tl.make_tensor_descriptor(k_ptr + offset_k_ptr, shape=[KN, KHD], strides=[stride_kn, stride_khd], block_shape=[BLOCK_SIZE_N, triton.next_power_of_2(KHD)])
        v_desc = tl.make_tensor_descriptor(v_ptr + offset_v_ptr, shape=[VN, VHD], strides=[stride_vn, stride_vhd], block_shape=[BLOCK_SIZE_N, triton.next_power_of_2(VHD)])
    else:
        offs_qhd = tl.arange(0, triton.next_power_of_2(QHD))
        offs_khd = tl.arange(0, triton.next_power_of_2(KHD))
        offs_vhd = tl.arange(0, triton.next_power_of_2(VHD))

    if use_tensor_descriptors_for_scales:
        if qk_is_quantized:
            q_scale_desc = tl.make_tensor_descriptor(q_scale_ptr + offset_q, shape=[QN], strides=[1,], block_shape=[BLOCK_SIZE_M])
            k_scale_desc = tl.make_tensor_descriptor(k_scale_ptr + offset_k, shape=[KN], strides=[1,], block_shape=[BLOCK_SIZE_N])
            q_scale = q_scale_desc.load([start_m_block])[:, None].to(tl.float32)
        if pv_is_quantized:
            v_scale_desc = tl.make_tensor_descriptor(v_scale_ptr + offset_v, shape=[VN], strides=[1,], block_shape=[BLOCK_SIZE_N])
    else:
        if qk_is_quantized:
            q_scale = tl.load(q_scale_ptr + offset_q + offs_m[:, None], mask=offs_m[:, None] < QN, other=0.0).to(tl.float32)

    if do_mask:
        if use_tensor_descriptors_for_masks:
            offset_mask = off_z_64 * ((MH * MQN) if (MZ != 1 and QZ != 1) else 0) + off_h_64 * (MQN if (MH != 1 and QH != 1) else 0)
            mask_desc = tl.make_tensor_descriptor(mask_ptr + offset_mask * MKN, shape=[QN, MKN], strides=[(MKN if (MQN != 1 and QN != 1) else 0), 1], block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N])
            if MKN == 1 and KN != 1:
                mask_cols = tl.arange(0, BLOCK_SIZE_N)[None, :]
        else:
            mask_other = 0 if (mask_ptr.type.element_ty == tl.int1 or mask_ptr.type.element_ty == tl.int8) else 0.0 # pylint: disable=consider-using-in
            offset_mask = (off_z_64 * ((MH * MQN * MKN) if MZ != 1 else 0)) + (off_h_64 * ((MQN * MKN) if MH != 1 else 0)) + (offs_m[:, None] * (MKN if (MQN != 1 and QN != 1) else 0))

    if do_block_mask:
        # the loop walks only the kept kv blocks of this program's query block, in ascending order, so
        # the body stays branch free and keeps its pipelining; every tile sits inside one mask block.
        # The lists are contiguous, broadcast over batch and heads by shape like the token mask, and
        # padded to the chunk sizes, so their descriptors need nothing beyond the shapes and every
        # load coordinate is chunk aligned
        tl.static_assert(BLOCK_MASK_M % BLOCK_SIZE_M == 0, "BLOCK_SIZE_M must divide BLOCK_MASK_M")
        tl.static_assert(BLOCK_MASK_N % BLOCK_SIZE_N == 0, "BLOCK_SIZE_N must divide BLOCK_MASK_N")
        SUB_TILES = BLOCK_MASK_N // BLOCK_SIZE_N
        NQB = (QN + BLOCK_MASK_M - 1) // BLOCK_MASK_M
        NKB = (KN + BLOCK_MASK_N - 1) // BLOCK_MASK_N
        NQB_PAD = ((NQB + BLOCK_COUNT_CHUNK - 1) // BLOCK_COUNT_CHUNK) * BLOCK_COUNT_CHUNK
        NKB_PAD = ((NKB + BLOCK_INDEX_CHUNK - 1) // BLOCK_INDEX_CHUNK) * BLOCK_INDEX_CHUNK
        q_block = start_m_block // BLOCK_MASK_M
        offs_count = tl.arange(0, BLOCK_COUNT_CHUNK)
        offs_index = tl.arange(0, BLOCK_INDEX_CHUNK)
        offset_lists = off_z_64 * (BH if BZ != 1 else 0) + (off_h_64 if BH != 1 else 0)
        if use_tensor_descriptors_for_scales:
            index_desc = tl.make_tensor_descriptor(block_index_ptr + (offset_lists * NQB + q_block) * NKB_PAD, shape=[NKB_PAD], strides=[1,], block_shape=[BLOCK_INDEX_CHUNK])
            count_desc = tl.make_tensor_descriptor(block_count_ptr + offset_lists * NQB_PAD, shape=[NQB_PAD], strides=[1,], block_shape=[BLOCK_COUNT_CHUNK])
            counts = count_desc.load([(q_block // BLOCK_COUNT_CHUNK) * BLOCK_COUNT_CHUNK])
        else:
            index_base_ptr = block_index_ptr + (offset_lists * NQB + q_block) * NKB_PAD
            counts = tl.load(block_count_ptr + offset_lists * NQB_PAD + (q_block // BLOCK_COUNT_CHUNK) * BLOCK_COUNT_CHUNK + offs_count)
        num_tiles = tl.sum(tl.where(offs_count == (q_block % BLOCK_COUNT_CHUNK), counts, 0)) * SUB_TILES
    else:
        num_tiles = tl.cdiv(KN, BLOCK_SIZE_N)

    if use_tensor_descriptors:
        q = q_desc.load([start_m_block, 0])
    else:
        q = tl.load(q_ptr + offset_q_ptr + (offs_m[:, None] * stride_qn) + (offs_qhd[None, :] * stride_qhd), mask=(offs_m[:, None] < QN) & (offs_qhd[None, :] < QHD), other=0.0 if q_ptr.type.element_ty != tl.int8 else 0)

    m_i = tl.full([BLOCK_SIZE_M], float("-inf"), dtype=tl.float32)
    l_i = tl.full([BLOCK_SIZE_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_SIZE_M, triton.next_power_of_2(VHD)], dtype=tl.float32)

    if use_fp16_accum:
        if qk_is_quantized and q_ptr.type.element_ty == tl.float16:
            fp16_scale_qk = 65536.0 * KHD
            in_scale_qk = 1.0 / (65536.0 * KHD)**0.5
            q = tl.mul(q.to(tl.float32), in_scale_qk).to(tl.float16)
            q_scale *= fp16_scale_qk # pylint: disable=undefined-variable
        if pv_is_quantized and v_ptr.type.element_ty == tl.float16:
            fp16_scale_pv = 65536.0 * BLOCK_SIZE_N
            in_scale_pv = 1.0 / (65536.0 * BLOCK_SIZE_N)**0.5

    for tile in tl.range(0, num_tiles):
        if do_block_mask:
            # one chunk of the index list through the descriptor, the entry picked out by a masked reduction;
            # a sub tile past the end of a ragged last block loads zeros and masks itself out below
            block_pos = tile // SUB_TILES
            if use_tensor_descriptors_for_scales:
                chunk = index_desc.load([(block_pos // BLOCK_INDEX_CHUNK) * BLOCK_INDEX_CHUNK])
            else:
                chunk = tl.load(index_base_ptr + offs_index + (block_pos // BLOCK_INDEX_CHUNK) * BLOCK_INDEX_CHUNK)
            block_n = tl.sum(tl.where(offs_index == (block_pos % BLOCK_INDEX_CHUNK), chunk, 0))
            start_n = block_n * BLOCK_MASK_N + (tile % SUB_TILES) * BLOCK_SIZE_N
        else:
            start_n = tile * BLOCK_SIZE_N
        offs_n = start_n + blocks_n
        if not (is_causal and ((start_m_block + BLOCK_SIZE_M) <= start_n)):
            skip = False
            if do_mask:
                if use_tensor_descriptors_for_masks:
                    if MKN == 1 and KN != 1:
                        mask = mask_desc.load([start_m_block, 0])
                        if mask.dtype == tl.int8 or mask.dtype == tl.int1: # pylint: disable=consider-using-in
                            mask = tl.max(tl.where(mask_cols == 0, mask, 0), axis=1, keep_dims=True).to(tl.int1)
                        else:
                            mask = tl.max(tl.where(mask_cols == 0, mask, float("-inf")), axis=1, keep_dims=True).to(tl.float32)
                    else:
                        mask = mask_desc.load([start_m_block, start_n])
                else:
                    if MKN == 1 and KN != 1:
                        mask = tl.load(mask_ptr + offset_mask, mask=offs_m[:, None] < QN, other=mask_other)
                    else:
                        mask = tl.load(mask_ptr + offset_mask + offs_n[None, :], mask=(offs_m[:, None] < QN) & (offs_n[None, :] < MKN), other=mask_other)
                mask_max = tl.max(mask)
                if mask.dtype == tl.int8:
                    mask = mask.to(tl.int1)
                elif mask.dtype != tl.int1:
                    mask = mask.to(tl.float32)
                if mask.dtype == tl.int1:
                    if mask_max == 0:
                        skip = True
                elif mask_max == float("-inf"):
                    skip = True
            if not skip:
                if use_tensor_descriptors:
                    k = k_desc.load([start_n, 0]).T
                else:
                    k = tl.load(k_ptr + offset_k_ptr + (offs_n[None, :] * stride_kn) + (offs_khd[:, None] * stride_khd), mask=(offs_n[None, :] < KN) & (offs_khd[:, None] < KHD), other=0.0 if k_ptr.type.element_ty != tl.int8 else 0)
                if qk_is_quantized:
                    if use_tensor_descriptors_for_scales:
                        k_scale = k_scale_desc.load([start_n])[None, :].to(tl.float32)
                    else:
                        k_scale = tl.load(k_scale_ptr + offset_k + offs_n[None, :], mask=offs_n[None, :] < KN, other=0.0).to(tl.float32)
                    if q.dtype == tl.int8:
                        qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) #pylint: disable=used-before-assignment,possibly-used-before-assignment
                    elif use_fp16_accum and q.dtype == tl.float16:
                        k = tl.mul(k.to(tl.float32), in_scale_qk).to(tl.float16)
                        qk = tl.dot(q, k, out_dtype=tl.float16).to(tl.float32)
                    else:
                        qk = tl.dot(q, k, out_dtype=tl.float32)
                    qk *= q_scale
                    qk *= k_scale
                else:
                    qk = tl.dot(q, k, out_dtype=tl.float32)
                qk *= log2_sm_scale

                if is_causal and start_m_block < (start_n + BLOCK_SIZE_N):
                    qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))
                if do_mask:
                    if mask.dtype == tl.int1:
                        qk = tl.where(mask, qk, float("-inf"))
                    else:
                        qk = tl.fma(mask, 1.4426950408889634, qk)
                if do_k_mask and (start_n + BLOCK_SIZE_N) > KN:
                    qk = tl.where(offs_n[None, :] < KN, qk, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                alpha = tl.sub(m_i, m_ij)
                if do_mask:
                    alpha = tl.where((m_i == float("-inf")) & (m_ij == float("-inf")), 0.0, alpha)
                    qk -= tl.where(m_ij == float("-inf"), 0.0, m_ij)[:, None]
                else:
                    qk -= m_ij[:, None]
                m_i = m_ij
                p = tl.exp2(qk)
                alpha = tl.exp2(alpha)
                l_i = tl.fma(l_i, alpha, tl.sum(p, 1))
                acc *= alpha[:, None]

                if use_tensor_descriptors:
                    v = v_desc.load([start_n, 0])
                else:
                    v = tl.load(v_ptr + offset_v_ptr + (offs_n[:, None] * stride_vn) + (offs_vhd[None, :] * stride_vhd), mask=(offs_n[:, None] < VN) & (offs_vhd[None, :] < VHD), other=0.0 if v_ptr.type.element_ty != tl.int8 else 0)
                if pv_is_quantized:
                    if use_tensor_descriptors_for_scales:
                        v_scale = v_scale_desc.load([start_n])[None, :].to(tl.float32)
                    else:
                        v_scale = tl.load(v_scale_ptr + offset_v + offs_n[None, :], mask=offs_n[None, :] < VN, other=0.0).to(tl.float32)
                    p *= v_scale
                    p_scale = tl.max(p, 1)[:, None]
                    if v.dtype == tl.int8:
                        p_scale *= 1.0 / 127.0
                        p_scale = tl.where(p_scale <= 2e-38, 1.0, p_scale)
                        p = tl.clamp(tl.floor(tl.fma(p, tl.fdiv(1.0, p_scale), 0.5)), -128.0, 127.0).to(tl.int8)
                        pv = tl.dot(p, v, out_dtype=tl.int32).to(tl.float32)
                    else:
                        max_val = 65504.0 if v.dtype == tl.float16 else 448.0
                        p_scale *= 1.0 / max_val
                        p_scale = tl.where(p_scale <= 2e-38, 1.0, p_scale)
                        p = tl.clamp(tl.mul(p, tl.fdiv(1.0, p_scale)), -max_val, max_val).to(v.dtype)
                        if use_fp16_accum and v.dtype == tl.float16:
                            p_scale *= fp16_scale_pv # pylint: disable=used-before-assignment,possibly-used-before-assignment
                            p = tl.mul(p.to(tl.float32), in_scale_pv).to(tl.float16) # pylint: disable=used-before-assignment,possibly-used-before-assignment
                            v = tl.mul(v.to(tl.float32), in_scale_pv).to(tl.float16) # pylint: disable=used-before-assignment,possibly-used-before-assignment
                            pv = tl.dot(p, v, out_dtype=tl.float16).to(tl.float32)
                        else:
                            pv = tl.dot(p, v, out_dtype=tl.float32)
                    acc = tl.fma(pv, p_scale, acc)
                elif use_fp16_accum:
                    acc += tl.dot(p.to(tl.float16), v.to(tl.float16), out_dtype=tl.float16).to(tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)

    acc = tl.fdiv(acc, l_i[:, None]).to(out_ptr.type.element_ty)
    if use_tensor_descriptors:
        out_desc = tl.make_tensor_descriptor(out_ptr + offset_q * VHD, shape=[QN, VHD], strides=[VHD, 1], block_shape=[BLOCK_SIZE_M, triton.next_power_of_2(VHD)])
        out_desc.store([start_m_block, 0], acc)
    else:
        tl.store(out_ptr + offset_q * VHD + offs_m[:, None] * VHD + offs_vhd[None, :], acc, mask=(offs_m[:, None] < QN) & (offs_vhd[None, :] < VHD))
    if save_lse:
        l_i = -tl.add(m_i, tl.log2(l_i))
        if do_mask:
            l_i = tl.where(l_i == float("inf"), 0.0, l_i)
        l_i = l_i.to(lse_ptr.type.element_ty)
        if use_tensor_descriptors_for_scales:
            lse_desc = tl.make_tensor_descriptor(lse_ptr + offset_q, shape=[QN], strides=[1,], block_shape=[BLOCK_SIZE_M])
            lse_desc.store([start_m_block], l_i)
        else:
            tl.store(lse_ptr + offset_q + offs_m, l_i, mask=offs_m < QN)


@inference_context()
def sdnq_atten_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float = 1.0,
    use_fp16_accum: bool = False,
    use_tensor_descriptors: bool | None = None,
    out_dtype: torch.dtype = torch.float32,
    return_lse: bool = False,
    block_count: torch.Tensor | None = None,
    block_index: torch.Tensor | None = None,
    block_mask_m: int = 0,
    block_mask_n: int = 0,
)-> tuple[torch.Tensor, torch.Tensor | None]:
    QZ, QH, QN, _ = query.shape
    _, _, KN, _ = key.shape
    _, _, VN, VHD = value.shape
    (
        use_tensor_descriptors,
        use_tensor_descriptors_for_scales,
        use_tensor_descriptors_for_masks,
    ) = check_tensor_descriptors(
        query, key, value,
        query_scale=query_scale,
        key_scale=key_scale,
        value_scale=value_scale,
        attn_mask=attn_mask,
        use_tensor_descriptors=use_tensor_descriptors,
    )
    if block_count is not None or block_index is not None:
        check_block_lists(block_count, block_index, QZ, QH, QN, KN, block_mask_m, block_mask_n)
    else:
        block_mask_m = block_mask_n = 0
    def grid(META):
        return (triton.cdiv(QN, META["BLOCK_SIZE_M"]) * QH, QZ)
    out = torch.empty((QZ, QH, QN, VHD), dtype=out_dtype, device=query.device)
    lse = torch.empty((QZ, QH, QN), dtype=torch.float32, device=query.device) if return_lse else None
    wrap_triton(sdnq_attn_kernel)[grid](
        query, key, value,
        query_scale, key_scale, value_scale,
        out, lse, attn_mask, block_count, block_index, sm_scale,
        (1 if is_causal else 0),
        (1 if attn_mask is not None else 0),
        (1 if block_count is not None else 0),
        (1 if return_lse else 0),
        (1 if use_fp16_accum else 0),
        (1 if use_tensor_descriptors else 0),
        (1 if use_tensor_descriptors_for_scales else 0),
        (1 if use_tensor_descriptors_for_masks else 0),
        *query.shape, *key.shape, *value.shape,
        *(attn_mask.shape if attn_mask is not None else (0, 0, 0, 0)),
        *query.stride(), *key.stride(), *value.stride(),
        block_mask_m, block_mask_n, block_count_chunk, block_index_chunk,
        *(block_count.shape[:2] if block_count is not None else (0, 0)),
        (1 if query_scale is not None else 0),
        (1 if value_scale is not None else 0),
        str(query.dtype), str(value.dtype), str(out.dtype),
        str(attn_mask.dtype if attn_mask is not None else None),
        (math.ceil(QN / block_size_divisor) if QN <= block_size_threshold else -1),
        (math.ceil(KN / block_size_divisor) if KN <= block_size_threshold else -1),
        (math.ceil(VN / block_size_divisor) if VN <= block_size_threshold else -1),
        block_size_divisor, block_size_threshold,
        (1 if query.is_contiguous() else 0),
        (1 if key.is_contiguous() else 0),
        (1 if value.is_contiguous() else 0),
    )
    return out, lse


@triton_op("sdnq::triton_atten_fwd", mutates_args={})
@inference_context()
def sdnq_triton_atten_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float = 1.0,
    use_fp16_accum: bool = False,
    use_tensor_descriptors: bool | None = None,
    out_dtype: torch.dtype = torch.float32,
    block_count: torch.Tensor | None = None,
    block_index: torch.Tensor | None = None,
    block_mask_m: int = 0,
    block_mask_n: int = 0,
) -> torch.Tensor:
    return sdnq_atten_fwd(
        query, key, value,
        query_scale, key_scale, value_scale,
        attn_mask=attn_mask,
        is_causal=is_causal,
        sm_scale=sm_scale,
        use_fp16_accum=use_fp16_accum,
        use_tensor_descriptors=use_tensor_descriptors,
        out_dtype=out_dtype,
        return_lse=False,
        block_count=block_count,
        block_index=block_index,
        block_mask_m=block_mask_m,
        block_mask_n=block_mask_n,
    )[0]


@triton_op("sdnq::triton_atten_lse_fwd", mutates_args={})
@inference_context()
def sdnq_triton_atten_lse_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float = 1.0,
    use_fp16_accum: bool = False,
    use_tensor_descriptors: bool | None = None,
    out_dtype: torch.dtype = torch.float32,
    block_count: torch.Tensor | None = None,
    block_index: torch.Tensor | None = None,
    block_mask_m: int = 0,
    block_mask_n: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sdnq_atten_fwd(
        query, key, value,
        query_scale, key_scale, value_scale,
        attn_mask=attn_mask,
        is_causal=is_causal,
        sm_scale=sm_scale,
        use_fp16_accum=use_fp16_accum,
        use_tensor_descriptors=use_tensor_descriptors,
        out_dtype=out_dtype,
        return_lse=True,
        block_count=block_count,
        block_index=block_index,
        block_mask_m=block_mask_m,
        block_mask_n=block_mask_n,
    )


def get_block_list_dims(rows: int, cols: int, row_block: int, col_block: int) -> tuple[int, int, int, int]:
    # the kernel reads both lists through descriptors in fixed chunks, so their last dims are padded to the chunk sizes
    row_blocks = triton.cdiv(rows, row_block)
    col_blocks = triton.cdiv(cols, col_block)
    return row_blocks, triton.cdiv(row_blocks, block_count_chunk) * block_count_chunk, col_blocks, triton.cdiv(col_blocks, block_index_chunk) * block_index_chunk


def check_block_lists(block_count: torch.Tensor | None, block_index: torch.Tensor | None, batch: int, heads: int, rows: int, cols: int, row_block: int, col_block: int) -> None:
    # per row block: how many column blocks are kept, and their indices in ascending order; contiguous, batch and head
    # dims of size 1 broadcast, padded to the chunk sizes (get_block_mask_input builds both from an int8 mask). The
    # backward's dkv pass hands the transposed geometry, so rows and columns are named rather than fixed to q and kv
    if block_count is None or block_index is None:
        raise ValueError("SDNQ Triton Atten: block_count and block_index go together")
    if block_count.ndim != 3 or block_count.dtype != torch.int32 or block_index.ndim != 4 or block_index.dtype != torch.int32:
        raise ValueError(f"SDNQ Triton Atten: block_count must be a 3D int32 tensor and block_index a 4D int32 tensor, got {block_count.ndim}D {block_count.dtype} and {block_index.ndim}D {block_index.dtype}")
    if row_block <= 0 or col_block <= 0:
        raise ValueError("SDNQ Triton Atten: a block mask needs block_mask_m and block_mask_n")
    if not block_count.is_contiguous() or not block_index.is_contiguous():
        raise ValueError("SDNQ Triton Atten: block_count and block_index must be contiguous")
    row_blocks, row_blocks_pad, _col_blocks, col_blocks_pad = get_block_list_dims(rows, cols, row_block, col_block)
    if block_count.shape[0] not in {1, batch} or block_count.shape[1] not in {1, heads} or block_count.shape[2] != row_blocks_pad or tuple(block_index.shape) != (*block_count.shape[:2], row_blocks, col_blocks_pad):
        raise ValueError(f"SDNQ Triton Atten: block_count {tuple(block_count.shape)} and block_index {tuple(block_index.shape)} do not match ({batch} or 1, {heads} or 1, {row_blocks_pad}) and (..., {row_blocks}, {col_blocks_pad}) for a {row_block}x{col_block} block over {rows}x{cols}")


def check_tensor_descriptors(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_output: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    grad_output_scale: torch.Tensor | None = None,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    use_tensor_descriptors: bool | None = None,
) -> tuple[bool, bool, bool]:
    if use_tensor_descriptors is not None:
        return use_tensor_descriptors, use_tensor_descriptors, use_tensor_descriptors
    if query.device.type == "xpu":
        return True, True, True
    if query.device.type != "cuda" or torch_backend == "rocm":
        return False, False, False
    use_tensor_descriptors = bool(
        check_tma_alignment(query)
        and check_tma_alignment(key)
        and check_tma_alignment(value)
        and check_tma_alignment(grad_output)
    )
    use_tensor_descriptors_for_scales = bool(
        check_tma_alignment(query_scale)
        and check_tma_alignment(key_scale)
        and check_tma_alignment(value_scale)
        and check_tma_alignment(grad_output_scale)
        and check_tma_alignment(delta)
        and check_tma_alignment(lse)
    )
    use_tensor_descriptors_for_masks = check_tma_alignment(attn_mask)
    return use_tensor_descriptors, use_tensor_descriptors_for_scales, use_tensor_descriptors_for_masks


@inference_context()
def get_block_mask_input(block_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    keep = block_mask != 0
    nqb, nkb = keep.shape[-2:]
    block_count = keep.sum(dim=-1, dtype=torch.int32)
    block_count = torch.nn.functional.pad(block_count, (0, triton.cdiv(nqb, block_count_chunk) * block_count_chunk - nqb)).contiguous()
    block_index = torch.argsort(keep.to(dtype=torch.int8), dim=-1, descending=True, stable=True).to(dtype=torch.int32)
    block_index = torch.nn.functional.pad(block_index, (0, triton.cdiv(nkb, block_index_chunk) * block_index_chunk - nkb)).contiguous()
    return block_count, block_index


@inference_context()
def quantize_qk_mm(
    query: torch.Tensor,
    key: torch.Tensor,
    smooth_k: bool = True,
    hadamard: torch.Tensor | None = None,
    hadamard_group_size: int = 256,
    matmul_dtype: str = "int8",
    quantize_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query = query.contiguous()
    key = key.contiguous()
    if matmul_dtype in {"auto", "enabled", "uint8"}:
        matmul_dtype = "int8"
    if smooth_k:
        if quantize_fp32 and key.dtype != torch.float32:
            key = key.to(dtype=torch.float32)
            key = key.sub_(key.mean(dim=2, keepdim=True))
        else:
            key = key.sub(key.mean(dim=2, keepdim=True))
    if hadamard is not None:
        query = rotate_hadamard(query.to(dtype=hadamard.dtype), group_size=hadamard_group_size, hadamard=hadamard)
        key = rotate_hadamard(key.to(dtype=hadamard.dtype), group_size=hadamard_group_size, hadamard=hadamard)
    if quantize_fp32:
        query = query.to(dtype=torch.float32)
        key = key.to(dtype=torch.float32)
    quantize_mm_func = quantize_int_mm if matmul_dtype.startswith("int") else quantize_fp_mm
    query, query_scale = quantize_mm_func(query, dim=-1, matmul_dtype=matmul_dtype)
    key, key_scale = quantize_mm_func(key, dim=-1, matmul_dtype=matmul_dtype)
    query_scale = query_scale.squeeze(-1)
    key_scale = key_scale.squeeze(-1)
    return query, query_scale, key, key_scale


def quantize_pv_mm(
    value: torch.Tensor,
    hadamard: torch.Tensor | None = None,
    hadamard_group_size: int = 256,
    pv_matmul_dtype: str | None = None,
    quantize_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    value = value.contiguous()
    if pv_matmul_dtype in {"enabled", "uint8"}:
        pv_matmul_dtype = "int8"
    if hadamard is not None:
        value = rotate_hadamard(value.to(dtype=hadamard.dtype), group_size=hadamard_group_size, hadamard=hadamard)
    quantize_mm_func_pv = quantize_int_mm if pv_matmul_dtype.startswith("int") else quantize_fp_mm
    if quantize_fp32:
        value = value.to(dtype=torch.float32)
    value, value_scale = quantize_mm_func_pv(value, dim=-1, matmul_dtype=pv_matmul_dtype)
    value_scale = value_scale.squeeze(-1)
    return value, value_scale


@inference_context()
def get_attn_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    scale: float | None = None,
    smooth_k: bool = True,
    use_hadamard: bool = False,
    hadamard_group_size: int = 256,
    matmul_dtype: str = "int8",
    pv_matmul_dtype: str | None = None,
    do_quantize: bool = True,
    quantize_fp32: bool = True,
    out_dtype: torch.dtype | None = None,
    block_mask: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor | None, torch.Tensor | None, torch.Tensor | None,
    torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None,
    float, torch.dtype, bool, int, bool, int,
]:
    QHD = query.shape[-1]
    VHD = value.shape[-1]
    if scale is None:
        scale = QHD ** -0.5
    if out_dtype is None:
        out_dtype = query.dtype

    if block_mask is not None:
        while block_mask.ndim < 4:
            block_mask = block_mask.unsqueeze(0)
        block_count, block_index = get_block_mask_input_compiled(block_mask)
    else:
        block_count = block_index = None

    if attn_mask is not None:
        while attn_mask.ndim < 4:
            attn_mask = attn_mask.unsqueeze(0)
        attn_mask = attn_mask.contiguous()
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.view(dtype=torch.int8)

    if do_quantize:
        quantize_qk = bool(matmul_dtype not in {None, "none", "no", "disabled"})
        quantize_pv = bool(pv_matmul_dtype not in {None, "auto", "none", "no", "disabled"})
    else:
        quantize_qk = quantize_pv = False

    hadamard_qk = None
    if use_hadamard and quantize_qk:
        use_hadamard_qk, hadamard_group_size_qk = get_hadamard_group_size(QHD, hadamard_group_size)
        if use_hadamard_qk:
            hadamard_qk = get_hadamard(hadamard_group_size_qk, dtype=query.dtype, device=query.device)
    else:
        use_hadamard_qk = False
        hadamard_group_size_qk = 0

    hadamard_pv = None
    if use_hadamard and quantize_pv:
        use_hadamard_pv, hadamard_group_size_pv = get_hadamard_group_size(VHD, hadamard_group_size)
        if use_hadamard_pv:
            hadamard_pv = get_hadamard(hadamard_group_size_pv, dtype=value.dtype, device=value.device)
    else:
        use_hadamard_pv = False
        hadamard_group_size_pv = 0

    if quantize_qk:
        query, query_scale, key, key_scale = quantize_qk_mm(
            query, key,
            smooth_k=smooth_k,
            hadamard=hadamard_qk,
            hadamard_group_size=hadamard_group_size_qk,
            matmul_dtype=matmul_dtype,
            quantize_fp32=quantize_fp32,
        )
    else:
        query_scale = key_scale = None
        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()

    if quantize_pv:
        value, value_scale = quantize_pv_mm(
            value,
            hadamard=hadamard_pv,
            hadamard_group_size=hadamard_group_size_pv,
            pv_matmul_dtype=pv_matmul_dtype,
            quantize_fp32=quantize_fp32,
        )
    else:
        value_scale = None
        if value.stride(-1) != 1:
            value = value.contiguous()

    return (
        query, key, value, query_scale, key_scale, value_scale,
        attn_mask, block_mask, block_count, block_index, hadamard_pv, scale, out_dtype,
        use_hadamard_qk, hadamard_group_size_qk, use_hadamard_pv, hadamard_group_size_pv,
    )


@inference_context()
def sdnq_triton_atten(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0, # pylint: disable=unused-argument
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False, # pylint: disable=unused-argument
    smooth_k: bool = True,
    use_hadamard: bool = False,
    hadamard_group_size: int = 256,
    matmul_dtype: str = "int8",
    pv_matmul_dtype: str | None = None,
    do_quantize: bool = True,
    quantize_fp32: bool = True,
    use_fp16_accum: bool = False,
    use_tensor_descriptors: bool | None = None,
    out_dtype: torch.dtype | None = None,
    return_backward: bool = False,
    block_mask: torch.Tensor | None = None,
    block_mask_m: int = 0,
    block_mask_n: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float, bool, int]:
    (
        query, key, value, query_scale, key_scale, value_scale,
        attn_mask, block_mask, block_count, block_index, hadamard_pv, scale, out_dtype,
        use_hadamard_qk, hadamard_group_size_qk, use_hadamard_pv, hadamard_group_size_pv,
    ) = get_attn_inputs(
        query, key, value,
        attn_mask=attn_mask, scale=scale, smooth_k=smooth_k,
        use_hadamard=use_hadamard, hadamard_group_size=hadamard_group_size,
        matmul_dtype=matmul_dtype, pv_matmul_dtype=pv_matmul_dtype,
        do_quantize=do_quantize, quantize_fp32=quantize_fp32,
        out_dtype=out_dtype, block_mask=block_mask,
    )

    if return_backward:
        out, lse = sdnq_triton_atten_lse_fwd(
            query, key, value,
            query_scale, key_scale, value_scale,
            attn_mask=attn_mask,
            is_causal=is_causal,
            sm_scale=scale,
            use_fp16_accum=use_fp16_accum,
            use_tensor_descriptors=use_tensor_descriptors,
            out_dtype=out_dtype,
            block_count=block_count,
            block_index=block_index,
            block_mask_m=block_mask_m,
            block_mask_n=block_mask_n,
        )
    else:
        out = sdnq_triton_atten_fwd(
            query, key, value,
            query_scale, key_scale, value_scale,
            attn_mask=attn_mask,
            is_causal=is_causal,
            sm_scale=scale,
            use_fp16_accum=use_fp16_accum,
            use_tensor_descriptors=use_tensor_descriptors,
            out_dtype=out_dtype,
            block_count=block_count,
            block_index=block_index,
            block_mask_m=block_mask_m,
            block_mask_n=block_mask_n,
        )

    if use_hadamard_pv:
        out = rotate_hadamard_compiled(out, group_size=hadamard_group_size_pv, hadamard=hadamard_pv)

    if return_backward:
        return (
            out, lse, query, key, value,
            query_scale, key_scale, value_scale,
            attn_mask, block_mask, scale,
            use_hadamard_qk, hadamard_group_size_qk,
            use_hadamard_pv, hadamard_group_size_pv,
        )
    return out


quantize_qk_mm = compile_func(quantize_qk_mm)
quantize_pv_mm = compile_func(quantize_pv_mm)
get_block_mask_input_compiled = compile_func(get_block_mask_input)
