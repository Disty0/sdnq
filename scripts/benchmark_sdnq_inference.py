import time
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


def get_tflops(it_s: float, m: int, n: int, k: int, bias: bool) -> float:
    return round(it_s * ((2*m*k*n) + ((1 if bias else 0) * n * m)) / (10**12), 2)


def benchmark_linear(name: str, linear: torch.nn.Linear, x: torch.Tensor, steps: int):
    assert x.ndim == 2
    try:
        print(name)
        sync_func = get_sync_func(x.device)
        z = linear(x)
        sync_func(x.device)
        t0 = time.time()
        for _ in tqdm(range(steps)):
            z = linear(x)
            sync_func(x.device)
        t1 = time.time()
        return get_tflops(steps/(t1 - t0), x.shape[0],z.shape[1],x.shape[1], linear.bias is not None)
    except Exception as e:
        print(f"{name} test failed: {e}")
        return 0


@torch.no_grad()
def main(
    steps: int = 50,
    mnk: int = 8192,
    dtype: torch.dtype | str = None,
    device: str | None = None,
    bias: bool = True,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> None:
    import sdnq.common
    import sdnq.kernel_wrappers
    import sdnq.quantizer
    from sdnq import SDNQConfig, sdnq_quantize_layer

    if device is None:
        device = sdnq.common.torch_device
    if dtype is None:
        dtype = sdnq.common.torch_device_dtype
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    if m is None:
        m = 2*mnk
    if n is None:
        n = mnk
    if k is None:
        k = mnk//2

    x = torch.randn(m,k, device=device, dtype=dtype).requires_grad_(False)

    pytorch_float_tflops = benchmark_linear("PyTorch Float", torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), x, steps)

    sdnq_int8_tflops = benchmark_linear("SDNQ INT8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1))[0], x, steps)
    sdnq_int8_hadamard_tflops = benchmark_linear("SDNQ INT8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1, use_hadamard=True))[0], x, steps)

    sdnq_uint8_tflops = benchmark_linear("SDNQ UINT8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1))[0], x, steps)
    sdnq_uint8_hadamard_tflops = benchmark_linear("SDNQ UINT8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1, use_hadamard=True))[0], x, steps)

    sdnq_fp8_tflops = benchmark_linear("SDNQ FP8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1))[0], x, steps)
    sdnq_fp8_hadamard_tflops = benchmark_linear("SDNQ FP8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp8", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1, use_hadamard=True))[0], x, steps)

    sdnq_fp16_tflops = benchmark_linear("SDNQ FP16", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp16", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1))[0], x, steps)
    sdnq_fp16_hadamard_tflops = benchmark_linear("SDNQ FP16 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp16", torch_dtype=dtype, use_quantized_matmul=True, group_size=-1, use_hadamard=True))[0], x, steps)

    sdnq_float_int16_tflops = benchmark_linear("SDNQ Float INT16", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int16", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_int12_tflops = benchmark_linear("SDNQ Float INT12", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int12", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_int8_tflops = benchmark_linear("SDNQ Float INT8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int8", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_int4_tflops = benchmark_linear("SDNQ Float INT4", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int4", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)

    sdnq_float_uint16_tflops = benchmark_linear("SDNQ Float UINT16", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint16", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_uint12_tflops = benchmark_linear("SDNQ Float UINT12", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint12", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_uint8_tflops = benchmark_linear("SDNQ Float UINT8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint8", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_uint4_tflops = benchmark_linear("SDNQ Float UINT4", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint4", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)

    sdnq_float_fp16_tflops = benchmark_linear("SDNQ Float FP16", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp16", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_fp12_tflops = benchmark_linear("SDNQ Float FP12", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp12", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_fp8_tflops = benchmark_linear("SDNQ Float FP8", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp8", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)
    sdnq_float_fp4_tflops = benchmark_linear("SDNQ Float FP4", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp4", torch_dtype=dtype, use_quantized_matmul=False))[0], x, steps)

    sdnq_float_int16_hadamard_tflops = benchmark_linear("SDNQ Float INT16 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int16", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_int12_hadamard_tflops = benchmark_linear("SDNQ Float INT12 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int12", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_int8_hadamard_tflops = benchmark_linear("SDNQ Float INT8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int8", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_int4_hadamard_tflops = benchmark_linear("SDNQ Float INT4 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="int4", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)

    sdnq_float_uint16_hadamard_tflops = benchmark_linear("SDNQ Float UINT16 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint16", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_uint12_hadamard_tflops = benchmark_linear("SDNQ Float UINT12 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint12", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_uint8_hadamard_tflops = benchmark_linear("SDNQ Float UINT8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint8", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_uint4_hadamard_tflops = benchmark_linear("SDNQ Float UINT4 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="uint4", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)

    sdnq_float_fp16_hadamard_tflops = benchmark_linear("SDNQ Float FP16 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp16", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_fp12_hadamard_tflops = benchmark_linear("SDNQ Float FP12 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp12", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_fp8_hadamard_tflops = benchmark_linear("SDNQ Float FP8 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp8", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)
    sdnq_float_fp4_hadamard_tflops = benchmark_linear("SDNQ Float FP4 Hadamard", sdnq_quantize_layer(torch.nn.Linear(k,n, bias=bias).to(device, dtype=dtype), SDNQConfig(weights_dtype="fp4", torch_dtype=dtype, use_quantized_matmul=False, use_hadamard=True))[0], x, steps)

    print("")
    print("==================================================")
    print("Platform:", platform.platform())
    print("Device:", get_device_name(device))
    print("Steps:", steps, "| MNK:", round((m*n*k)**(1/3)), "| Float:", dtype)
    print("M:", m, "| N:", n, "| K:", k, "| Bias:", bias)
    print("==================================================")
    print("Torch Compile:", sdnq.common.use_torch_compile)
    print("MM Kernel in Compile:", sdnq.kernel_wrappers.include_mm_kernel_in_compile)
    print("Contiguous INT8 MM:", sdnq.kernel_wrappers.use_contiguous_int8_mm)
    print("Contiguous FP16 MM:", sdnq.kernel_wrappers.use_contiguous_fp16_mm)
    print("Contiguous FP8 MM:", sdnq.kernel_wrappers.use_contiguous_fp8_mm)
    print("Tensorwise FP8 MM:", sdnq.kernel_wrappers.use_tensorwise_fp8_matmul)
    print("Triton MM:", sdnq.kernel_wrappers.use_triton_mm)
    print("Triton Scaled MM:", sdnq.kernel_wrappers.use_triton_scaled_mm)
    print("OpenVINO MM:", sdnq.kernel_wrappers.use_openvino_mm)
    print("==================================================")
    print("PyTorch Float TFLOPS:", pytorch_float_tflops)
    print("==================================================")
    print("SDNQ INT8 TFLOPS:", sdnq_int8_tflops)
    print("SDNQ UINT8 TFLOPS:", sdnq_uint8_tflops)
    print("SDNQ FP8 TFLOPS:", sdnq_fp8_tflops)
    print("SDNQ FP16 TFLOPS:", sdnq_fp16_tflops)
    print("==================================================")
    print("SDNQ INT8 Hadamard TFLOPS:", sdnq_int8_hadamard_tflops)
    print("SDNQ UINT8 Hadamard TFLOPS:", sdnq_uint8_hadamard_tflops)
    print("SDNQ FP8 Hadamard TFLOPS:", sdnq_fp8_hadamard_tflops)
    print("SDNQ FP16 Hadamard TFLOPS:", sdnq_fp16_hadamard_tflops)
    print("==================================================")
    print("SDNQ Float INT16 TFLOPS:", sdnq_float_int16_tflops)
    print("SDNQ Float INT12 TFLOPS:", sdnq_float_int12_tflops)
    print("SDNQ Float INT8 TFLOPS:", sdnq_float_int8_tflops)
    print("SDNQ Float INT4 TFLOPS:", sdnq_float_int4_tflops)
    print("==================================================")
    print("SDNQ Float UINT16 TFLOPS:", sdnq_float_uint16_tflops)
    print("SDNQ Float UINT12 TFLOPS:", sdnq_float_uint12_tflops)
    print("SDNQ Float UINT8 TFLOPS:", sdnq_float_uint8_tflops)
    print("SDNQ Float UINT4 TFLOPS:", sdnq_float_uint4_tflops)
    print("==================================================")
    print("SDNQ Float FP16 TFLOPS:", sdnq_float_fp16_tflops)
    print("SDNQ Float FP12 TFLOPS:", sdnq_float_fp12_tflops)
    print("SDNQ Float FP8 TFLOPS:", sdnq_float_fp8_tflops)
    print("SDNQ Float FP4 TFLOPS:", sdnq_float_fp4_tflops)
    print("==================================================")
    print("SDNQ Float INT16 Hadamard TFLOPS:", sdnq_float_int16_hadamard_tflops)
    print("SDNQ Float INT12 Hadamard TFLOPS:", sdnq_float_int12_hadamard_tflops)
    print("SDNQ Float INT8 Hadamard TFLOPS:", sdnq_float_int8_hadamard_tflops)
    print("SDNQ Float INT4 Hadamard TFLOPS:", sdnq_float_int4_hadamard_tflops)
    print("==================================================")
    print("SDNQ Float UINT16 Hadamard TFLOPS:", sdnq_float_uint16_hadamard_tflops)
    print("SDNQ Float UINT12 Hadamard TFLOPS:", sdnq_float_uint12_hadamard_tflops)
    print("SDNQ Float UINT8 Hadamard TFLOPS:", sdnq_float_uint8_hadamard_tflops)
    print("SDNQ Float UINT4 Hadamard TFLOPS:", sdnq_float_uint4_hadamard_tflops)
    print("==================================================")
    print("SDNQ Float FP16 Hadamard TFLOPS:", sdnq_float_fp16_hadamard_tflops)
    print("SDNQ Float FP12 Hadamard TFLOPS:", sdnq_float_fp12_hadamard_tflops)
    print("SDNQ Float FP8 Hadamard TFLOPS:", sdnq_float_fp8_hadamard_tflops)
    print("SDNQ Float FP4 Hadamard TFLOPS:", sdnq_float_fp4_hadamard_tflops)
    print("==================================================")
    print("")


if __name__ == "__main__":
    import os
    import argparse
    import logging

    os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "1")
    os.environ.setdefault("SDNQ_DEBUG_TRITON_AUTOTUNE", "1")
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")
    logging.getLogger("sdnq").setLevel(logging.DEBUG)

    parser = argparse.ArgumentParser(description="Benchmark SDNQ Inference MatMul and Quantization")
    parser.add_argument("--steps", default=100, type=int)
    parser.add_argument("--mnk", default=8192, type=int)
    parser.add_argument("--dtype", default=None, type=str)
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--no_bias", action=argparse.BooleanOptionalAction)
    parser.add_argument("-m", default=None, type=int)
    parser.add_argument("-n", default=None, type=int)
    parser.add_argument("-k", default=None, type=int)

    parser_args = parser.parse_args()
    main(
        steps=parser_args.steps,
        mnk=parser_args.mnk,
        dtype=parser_args.dtype,
        device=parser_args.device,
        bias=bool(not parser_args.no_bias),
        m=parser_args.m,
        n=parser_args.n,
        k=parser_args.k,
    )
