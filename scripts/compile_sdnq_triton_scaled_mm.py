import platform

import torch
try:
    import torchvulkan # pylint: disable=unused-import # noqa: F401
except Exception:
    pass

from tqdm import tqdm


def get_device_name(device: torch.device):
    import sdnq.kernel_wrappers
    device = torch.device(device)
    if sdnq.kernel_wrappers.use_openvino_mm and device.type == "cpu":
        from sdnq.kernels.openvino_mm import OV_DEVICE
        extra_device_str = str(OV_DEVICE) + " of "
    else:
        extra_device_str = ""
    if device.type in {"xpu", "cuda", "vulkan"}:
        return extra_device_str + getattr(torch, device.type).get_device_name(device)
    try:
        import cpuinfo
        cpu_dict = cpuinfo.get_cpu_info()
        return extra_device_str + cpu_dict.get("arch", cpu_dict.get("arch_string_raw", platform.machine())) + " " + cpu_dict.get("hardware_raw", cpu_dict.get("brand_raw", "Unkwnown"))
    except Exception:
        return extra_device_str + platform.machine() + " " + (platform.processor() or "Unknown")


def do_nothing(*args, **kwargs): # pylint: disable=unused-argument
    return


def get_sync_func(device: torch.device):
    device = torch.device(device)
    if device.type in {"xpu", "cuda", "vulkan"}:
        return getattr(torch, device.type).synchronize
    return do_nothing


def compile_mm_shapes(
    name: str,
    device: torch.device,
    mm_dtype: torch.dtype,
    shapes: list[tuple[int, int, int]],
    dtype: torch.dtype = torch.float32,
    bias_dtype: torch.dtype | None = None,
    use_tensorwise: bool = False,
    dequantize_fp32: bool = True,
    use_bias: bool = True,
    full_bias: bool = False,
):
    from sdnq.layers.linear.forward import check_mats
    from sdnq.kernels.triton_scaled_mm import sdnq_scaled_mm, sdnq_scaled_mm_kernel
    best_configs = []
    sync_func = get_sync_func(device)
    progress_bar = tqdm(total=len(shapes), desc=name.upper())
    for m, n, k in shapes:
        progress_bar.set_postfix({"m": m, "n": n, "k": k})
        a = torch.empty((m, k), dtype=mm_dtype, device=device)
        b = torch.empty((k, n), dtype=mm_dtype, device=device)
        a, b = check_mats(a, b, matmul_dtype=name.lower())
        scale_a = torch.empty((m,1) if not use_tensorwise else (1,), dtype=torch.float32 if dequantize_fp32 else dtype, device=device)
        scale_b = torch.empty((1,n) if not use_tensorwise else (1,), dtype=torch.float32 if dequantize_fp32 else dtype, device=device)
        bias = torch.empty((n,) if not full_bias else (m,n), dtype=(bias_dtype or dtype), device=device) if use_bias else None
        sdnq_scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, bias=bias, out_dtype=dtype)
        sync_func(device)
        progress_bar.update(1)
        best_configs.append(sdnq_scaled_mm_kernel.best_config.all_kwargs())
    return best_configs


@torch.no_grad()
def main(
    dtype: torch.dtype | str = None,
    device: str | None = None,
    use_tensorwise: bool = False,
    dequantize_fp32: bool = False,
    use_bias: bool = True,
    full_bias: bool = False,
    skip_int8: bool = False,
    skip_fp8: bool = False,
    skip_uint8: bool = False,
    skip_fp16: bool = False,
) -> None:
    import sdnq.common
    from sdnq.kernel_wrappers import is_fp8_mm_supported
    from sdnq.kernels.triton_scaled_mm import (
        USE_FP16_ACCUM,
        USE_TENSOR_DESCRIPTORS,
        block_size_divisor,
        block_size_threshold,
    )

    if device is None:
        device = sdnq.common.torch_device
    if dtype is None:
        dtype = sdnq.common.torch_device_dtype
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    mnk_list = [block_size_threshold * 2]
    current_mnk = block_size_divisor
    while current_mnk <= block_size_threshold:
        mnk_list.append(current_mnk)
        current_mnk += block_size_divisor
    shapes = [(m,n,k) for m in mnk_list for n in mnk_list for k in mnk_list]

    print("")
    print("==================================================")
    print(f"Compiling and Autotuning {len(shapes)} Triton MM shapes")
    print(f"Device: {device} | {get_device_name(device)}")
    print("==================================================")
    print(f"dtype: {dtype}, dequantize_fp32: {dequantize_fp32}")
    print(f"use_tensorwise: {use_tensorwise}, use_bias: {use_bias}, full_bias: {full_bias}")
    print(f"use_fp16_accum: {USE_FP16_ACCUM}, use_tensor_descriptors: {USE_TENSOR_DESCRIPTORS}")
    print("==================================================")
    print("")

    best_configs = []
    if not skip_int8:
        best_configs += compile_mm_shapes(
            name="INT8",
            device=device,
            mm_dtype=torch.int8,
            shapes=shapes,
            dtype=dtype,
            use_tensorwise=use_tensorwise,
            dequantize_fp32=dequantize_fp32,
            use_bias=use_bias,
            full_bias=full_bias,
        )

    if not skip_fp8 and is_fp8_mm_supported:
        best_configs += compile_mm_shapes(
            name="FP8",
            device=device,
            mm_dtype=torch.float8_e4m3fn,
            shapes=shapes,
            dtype=dtype,
            use_tensorwise=use_tensorwise,
            dequantize_fp32=dequantize_fp32,
            use_bias=use_bias,
            full_bias=full_bias,
        )

    if not skip_uint8:
        best_configs += compile_mm_shapes(
            name="UINT8",
            device=device,
            mm_dtype=torch.int8,
            shapes=shapes,
            dtype=dtype,
            bias_dtype=torch.float32 if dequantize_fp32 else dtype,
            use_tensorwise=use_tensorwise,
            dequantize_fp32=dequantize_fp32,
            use_bias=use_bias,
            full_bias=True,
        )

    if not skip_fp16:
        best_configs += compile_mm_shapes(
            name="FP16",
            device=device,
            mm_dtype=torch.float16,
            shapes=shapes,
            dtype=dtype,
            use_tensorwise=use_tensorwise,
            dequantize_fp32=dequantize_fp32,
            use_bias=use_bias,
            full_bias=full_bias,
        )

    m_list = []
    n_list = []
    k_list = []
    gm_list = []
    ns_list = []
    for config in best_configs:
        m_list.append(config["BLOCK_SIZE_M"])
        n_list.append(config["BLOCK_SIZE_N"])
        k_list.append(config["BLOCK_SIZE_K"])
        gm_list.append(config["GROUP_SIZE_M"])
        ns_list.append(config["num_stages"])
    m_list = map(str, sorted(set(m_list)))
    n_list = map(str, sorted(set(n_list)))
    k_list = map(str, sorted(set(k_list)))
    gm_list = map(str, sorted(set(gm_list)))
    ns_list = map(str, sorted(set(ns_list)))

    print("")
    print("==================================================")
    print(f"SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST={','.join(m_list)}")
    print(f"SDNQ_TRITON_MM_BLOCK_SIZE_N_LIST={','.join(n_list)}")
    print(f"SDNQ_TRITON_MM_BLOCK_SIZE_K_LIST={','.join(k_list)}")
    print(f"SDNQ_TRITON_MM_GROUP_SIZE_M_LIST={','.join(gm_list)}")
    print(f"SDNQ_TRITON_MM_NUM_STAGES_LIST={','.join(ns_list)}")
    print("==================================================")
    print("")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compile and Autotune Triton MatMul Kernels")
    parser.add_argument("--dtype", default=None, type=str)
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--use_tensorwise", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no_dequantize_fp32", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no_bias", action=argparse.BooleanOptionalAction)
    parser.add_argument("--full_bias", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip_int8", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip_fp8", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip_uint8", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip_fp16", action=argparse.BooleanOptionalAction)

    parser_args = parser.parse_args()
    main(
        dtype=parser_args.dtype,
        device=parser_args.device,
        use_tensorwise=bool(parser_args.use_tensorwise),
        dequantize_fp32=bool(not parser_args.no_dequantize_fp32),
        use_bias=bool(not parser_args.no_bias),
        full_bias=bool(parser_args.full_bias),
        skip_int8=bool(parser_args.skip_int8),
        skip_fp8=bool(parser_args.skip_fp8),
        skip_uint8=bool(parser_args.skip_uint8),
        skip_fp16=bool(parser_args.skip_fp16),
    )
