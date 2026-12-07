# SDNQ: SD.Next Quantization Engine

SD.Next Quantization provides full cross-platform quantization to reduce memory usage and increase performance for any device.  
- SDNQ is written fully in PyTorch and can be compiled with torch.compile into different backends such as Inductor and OpenVINO.  
- SDNQ can run on any device (MPS (Apple Mac), NPU, CPU, ARM, Android, Vulkan etc.) with PyTorch Eager fallback mode.  
  - CUDA (Nvidia GPU), ROCm (AMD GPU), XPU (Intel GPU) and CPU devices utilizes the faster Triton or Inductor backends by default if Triton or Inductor is available.  
- SDNQ supports every quantization type from 1 bit to 16 bits including int, uint, fp and ufp types totaling to 176 storage types for inference and training.  
- SDNQ supports Hadamard Rotations, SVD Quantization, Lloyd-Max Codebook Quantization and Double Quantization on both quantized weights and quantized matmul for inference and training.  
- SDNQ supports fast INT8, UINT8, FP8 and FP16 quantized matmul on supported Nvidia, AMD and Intel GPUs for inference and training with any quantized weights type.  
- SDNQ supports fast INT8, UINT8 and FP16 quantized mamtul on any x86 or ARM CPUs and Intel NPUs via OpenVINO (requires manual installation of OpenVINO via `pip install openvino`).  
- SDNQ supports full parameter quantized training with quantized weights and / or quantized matmul and also offers quantized optimizers for training.  
- SDNQ supports direct math to be done on the quantized model on training (aka supports updating the quantized model weights directy).  
- SDNQ also offers fast Quantized Attention kernels for Nvidia, AMD and Intel Arc GPUs with Triton.  
- SDNQ is natively supported in upstream Diffusers with `diffusers>=0.40.0`.  

For more info, please see the SD.Next SDNQ Wiki page: https://github.com/vladmandic/sdnext/wiki/SDNQ-Quantization  
You can also check out the Diffusers SDNQ Docs page: https://huggingface.co/docs/diffusers/main/en/quantization/sdnq


### Install command:  
```sh
pip install sdnq
```


### Example code to load pre-quantized models:  
Pre-quantized models can be found here: https://huggingface.co/collections/Disty0/sdnq  

```py
import torch
from sdnq import SDNQConfig # import sdnq to register it into transformers
pipe_or_quantized_model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16)
```

### Example code for enabling or disabling quantized matmul with a pre-quantized model:  
```py
from sdnq.loader import apply_sdnq_options_to_model
quantized_model = apply_sdnq_options_to_model(quantized_model, use_quantized_matmul=True)
```


### Example quantization config code for Diffusers and Transformers libraries:  

For more information about the options, see [SDNQ Wiki](https://github.com/vladmandic/sdnext/wiki/SDNQ-Quantization) and `SDNQConfig` docstring.  

```py
from sdnq import SDNQConfig
from sdnq.common import use_torch_compile as triton_is_available

sdnq_config = SDNQConfig(
    weights_dtype="int8", # see `sdnq.common.accepted_weight_dtypes` for all the supported dtypes.
    scale_dtype=None, # set this to a sdnq quantization dtype to enable double quantization of scales
    zero_point_dtype=None, # the default `None` will use scale_dtype
    quantized_matmul_dtype=None, # overrides the quantized matmul dtype to be different than weights_dtype format.
    group_size=0, # 0 means auto, -1 means row-wise, -2 means tensor-wise
    hadamard_group_size=256,
    svd_rank=32,
    svd_steps=8,
    codebook_steps=24,
    dynamic_loss_threshold=None, # None or negative number means auto select based on weights_dtype
    dynamic_loss_average_error_weight=0.5, # used to weight the dynamic quantization loss calculation
    dynamic_loss_max_row_error_weight=0.3, # used to weight the dynamic quantization loss calculation
    dynamic_loss_max_error_weight=0.2, # used to weight the dynamic quantization loss calculation
    weights_dtype_order=None, # an ordered list of weight dtypes to use (None will use the default cleaned up list, "full" will use all the supported dtypes)
    use_svd=False,
    use_hadamard=False,
    use_codebook=False, # Enabling this option will use Lloyd-Max quantization
    use_codebook_scale=False, # Enabling this option will enable use_codebook for double quantization.
    quant_conv=False,
    quant_embedding=False,
    use_quantized_matmul=triton_is_available, # use quantized matmul (False means no quantized matmul at all)
    use_quantized_matmul_conv=False,
    use_dynamic_quantization=False, # dynamically select a per layer quantization type based on the dynamic_loss_threshold
    dequantize_fp32=True, # keeps the quant scales in FP32 and compute the de-quant steps in FP32. Highly recommended to enable this option
    non_blocking=False,
    add_skip_keys=True,
    minimum_allowed_numel=16384, # layers that have less than minimum_allowed_numel elements in them will be skipped and added to modules_to_not_convert
    minimum_allowed_channel_size=32, # layers that have less than minimum_allowed_channel_size channels in them will be skipped and added to modules_to_not_convert
    modules_to_not_convert=["correction_coefs", "prediction_coefs", "lm_head", "embedding_projection"],
    modules_to_not_use_matmul=["x_embedder"],
    modules_dtype_dict={"int8": ["lm_head"]},
    modules_quant_config={"embed_tokens_per_layer": {"quantization_device": "cpu"}},
    quantization_device="cuda",
    return_device="cuda",
)

quantized_model = AutoModel.from_pretrained(model_path, quantization_config=sdnq_config)
```

### Example code for saving a quantized Diffusers or Transformers model:  

```py
pipe_or_quantized_model.save_pretrained("path_to_save_the_quantized_model")
```


### Example quantization code for post load quantization on any model:  

```py
from sdnq import sdnq_post_load_quant

model = sdnq_post_load_quant(
    model,
    **kwargs_are_the_same_as_SDNQConfig,
)
```


### Example code for using SDNQ Attention as SDPA replacement:  
```py
from functools import wraps

# inference only kernel:
from sdnq.kernels.triton_atten import sdnq_triton_atten

# for training:
#from sdnq.kernels.triton_atten_backward import sdnq_triton_atten_with_backward as sdnq_triton_atten

sdpa_pre_sdnq_atten = torch.nn.functional.scaled_dot_product_attention
@wraps(sdpa_pre_sdnq_atten)
def sdpa_sdnq_atten(query: torch.FloatTensor, key: torch.FloatTensor, value: torch.FloatTensor, attn_mask: torch.Tensor | None = None, dropout_p: float = 0.0, is_causal: bool = False, scale: float | None = None, enable_gqa: bool = False, **kwargs) -> torch.FloatTensor:
    if (
        query.device.type != "cpu"
        and (query.shape[-2] >= 32 and key.shape[-2] >= 32)
        and (query.shape[-2] > 512 or key.shape[-2] > 512) # Skip TE
        and query.shape[-3] > 1 # Skip VAE
    ):
        return sdnq_triton_atten(
            query=query, key=key, value=value, attn_mask=attn_mask,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            matmul_dtype="int8", # can be one of "disabled", "int8", "float8_e4m3fn", "float16".
            pv_matmul_dtype="disabled", # can be one of "disabled", "int8", "float8_e4m3fn", "float16".
            smooth_k=True,
            use_hadamard=False,
            hadamard_group_size=256,
            do_quantize=True, # Set this to False to disable the quantized matmul usage
            quantize_fp32=True, # Set this to False to disable upcasting to FP32 when quantizing
            use_fp16_accum=False, # Set this to True to use FP16 accumulaton with matmul_dtype="float16" and pv_matmul_dtype="float16" or "disabled"
            out_dtype=None, # Set this to a torch.dtype like torch.float32 if you want the output dtype to be different than inputs
        )
    else:
        if enable_gqa:
            kwargs["enable_gqa"] = enable_gqa
        return sdpa_pre_sdnq_atten(query=query, key=key, value=value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
torch.nn.functional.scaled_dot_product_attention = sdpa_sdnq_atten
```

Block-sparse attention: `sdnq_triton_atten` also takes `block_mask`, a bool or int8 tensor of shape `(batch or 1, heads or 1, ceil(QN / block_mask_m), ceil(KN / block_mask_n))` with `block_mask_m` and `block_mask_n` giving the block size in tokens. The kernel walks only the kept key blocks of each query block, the mask composes with `attn_mask`, and every autotune tile has to divide the block size (the default tile lists nest a 128x64 block). `sdnq_triton_atten_with_backward` takes the same three arguments and differentiates through the same selection.  


### Example code for quantized training:  

For more information about the options, see [SDNQ Wiki](https://github.com/vladmandic/sdnext/wiki/SDNQ-Quantization) and `SDNQConfig` docstring.  
Note:  
 - Safetensors serialization is not supported with SDNQ training.  
   Either don't use Safetensors serialization or convert the quantized model to standard SDNQ model before saving.  
   You can also use `scripts/dequantize_sdnq_training.py` to dequantize an SDNQ Training model saved to the disk.  

```py
from sdnq.training import sdnq_training_post_load_quant
from sdnq.common import use_torch_compile as triton_is_available

quantized_model = sdnq_training_post_load_quant(
    model,
    weights_dtype="uint8", # Check out `sdnq.common.accepted_weight_dtypes` for all the supported dtypes.
    scale_dtype=None, # set this to a sdnq quantization dtype to enable double quantization of scales
    zero_point_dtype=None, # the default `None` will use scale_dtype
    quantized_matmul_dtype=None, # overrides the quantized matmul dtype to be different than weights_dtype format.
    group_size=32, # 0 means auto, -1 means row-wise, -2 means tensor-wise
    hadamard_group_size=256,
    svd_rank=32,
    svd_steps=8,
    codebook_steps=24,
    use_svd=False,
    use_hadamard=False,
    use_codebook=False,
    use_codebook_scale=False,
    use_grad_ckpt=True, # disable this if you are not using gradient checkpointing
    use_quantized_matmul=triton_is_available, # use quantized matmul on the forward pass and the backward pass (False means no quantized matmul at all)
    use_static_quantization=True, # quantize the model weights (False means model weights will be kept unquantized and only quantized matmul (if enabled) will be used)
    use_stochastic_rounding=True,
    dequantize_fp32=True, # keeps the quant scales in FP32 and compute the de-quant steps in FP32. Highly recommended to enable this option
    non_blocking=False,
    add_skip_keys=True,
    minimum_allowed_numel=16384, # layers that have less than minimum_allowed_numel elements in them will be skipped and added to modules_to_not_convert
    minimum_allowed_channel_size=32, # layers that have less than minimum_allowed_channel_size channels in them will be skipped and added to modules_to_not_convert
    modules_to_not_convert=["correction_coefs", "prediction_coefs", "lm_head", "embedding_projection"],
    modules_to_not_use_matmul=["x_embedder"],
    modules_dtype_dict={"int8": ["lm_head"]},
    modules_quant_config={"embed_tokens_per_layer": {"quantization_device": "cpu"}},
    quantization_device="cuda",
    return_device="cuda",
)
```

### Example code for converting standard SDNQ model to training SDNQ Model:  

```py
from sdnq.training import convert_sdnq_model_to_training
from sdnq.common import use_torch_compile as triton_is_available
quantized_model = convert_sdnq_model_to_training(
    quantized_model,
    quantized_matmul_dtype=None, # overrides the quantized matmul dtype to be different than weights_dtype format.
    use_grad_ckpt=True, # disable this if you are not using gradient checkpointing
    use_quantized_matmul=triton_is_available, # use quantized matmul on the forward pass and the backward pass (False means no quantized matmul at all)
    use_stochastic_rounding=True,
    dequantize_fp32=True, # keeps the quant scales in FP32 and compute the de-quant steps in FP32. Highly recommended to enable this option
)
```

### Example code for converting training SDNQ model to standard SDNQ Model:  

```py
from sdnq.training import convert_training_model_to_sdnq
quantized_model = convert_training_model_to_sdnq(quantized_model)
```


### Example code for quantized optimizer states:  
```py
from sdnq.optim import Adafactor, AdamW, CAME, Lion, Muon
optimizer = AdamW(
    parameters,
    use_quantized_buffers=True,
    quantized_buffers_dtype="uint8",
    quantized_buffers_scale_dtype=None,
    quantized_buffers_zero_point_dtype=None,
    quantized_buffers_group_size=32,
    quantized_buffers_hadamard_group_size=256,
    quantized_buffers_svd_rank=32,
    quantized_buffers_svd_steps=8,
    quantized_buffers_codebook_steps=24,
    quantized_buffers_use_svd=False,
    quantized_buffers_use_hadamard=False,
    quantized_buffers_use_codebook=False,
    quantized_buffers_use_codebook_scale=False,
    final_norm_mode="clip", # can be one of ["none", "clip", "rms", "rms_clip", "relative", "muon"]
    use_kahan=False,
    use_cautious=False,
    use_stochastic_rounding=True,
    use_stochastic_buffers=True,
    use_torch_compile=False,
    offload_buffers=False,
    offload_non_blocking=True,
)
```


### Example code for quantized optimizer states for custom optimizers or Tensors:  

```py
from sdnq.training import SDNQTensor

state["exp_avg"] = SDNQTensor.from_float(
    torch.zeros_like(p),
    weights_dtype="int8",
    scale_dtype=None,
    zero_point_dtype=None,
    group_size=32,
    hadamard_group_size=256,
    svd_rank=32,
    svd_steps=8,
    codebook_steps=24,
    use_svd=False,
    use_hadamard=False,
    use_codebook=False,
    use_codebook_scale=False,
    use_stochastic_rounding=True,
    dequantize_fp32=True, # keeps the quant scales in FP32 and compute the de-quant steps in FP32. Highly recommended to enable this option
    layer_class_name=None, # can be "Linear", "Conv2d" etc.
)
```


### Environment Variables

- **SDNQ_USE_TORCH_COMPILE**: Overrides the default Triton and torch.compile test done by SDNQ.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_USE_CONTIGUOUS_MM**: Force the use of contiguous matmul instead of regular transposed matmul.  
  Some devices can perform much better with contiguous matmul.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_USE_TRITON_MM**: Use fused SDNQ Triton MM kernels instead of PyTorch.  
  AMD RDNA2 GPUs requires Triton MM kernels for INT8 MM support.  
  Intel GPUs runs much faster with SDNQ Triton MM kernels than PyTorch.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_USE_TRITON_SCALED_MM**:  
  Set this to `0` to disable fused SDNQ Triton MM kernels and use the regular unfused Triton MM kernels instead.  
  Can be `0` or `1`. Default is `1`  
- **SDNQ_TRITON_MM_USE_FP16_ACCUM**:  
  Set this to `1` to enable FP16 accumulation with FP16 matmul on SDNQ Triton MM kernels.  
  Can be `0` or `1`. Default is `0`  
- **SDNQ_TRITON_MM_USE_TENSOR_DESCRIPTORS**:  
  Set this to `0` to disable Tensor Descriptors on SDNQ Triton MM kernels.  
  Can be `0` or `1`. Default is `1`  
- **SDNQ_USE_OPENVINO_MM**: Force the use of OpenVINO MM kernels instead of PyTorch for CPUs.  
  OpenVINO MM kernels can outperform PyTorch by 30x on CPUs that doesn't have AVX512 support.  
  OpenVINO MM can still outperform PyTorch on CPUs with AVX512 support.  
  Requires manual installation of OpenVINO via `pip install openvino`.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_OPENVINO_DEVICE**: Overrides the default OpenVINO device used for OpenVINO MM.  
  Must be name of an OpenVINO device such as `CPU`. Default is `HETERO:NPU,CPU` if `NPU` is available else `CPU`  
- **SDNQ_USE_TENSORWISE_FP8_MM**: Force the use of software row-wise quantization via tensorwise kernels on unsupported hardware.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_INCLUDE_MM_KERNEL_IN_COMPILE**: Include the Fused MM Kernels in the torch.compile graph.  
  Can be `0` or `1`. Default is `0` if Fused MM Kernels are in use, else `1`.  
- **SDNQ_ALLOW_FP8_MM**: Overrides the default FP8 matmul support test done by SDNQ.  
  This option is used with the `use_dynamic_quantization` option and within the `apply_sdnq_options_to_module` function.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_ALLOW_FP8_COMPILE**: Overrides the torch.compile use with FP8 weights dtype.  
  Can be `0` or `1`. Default is None (auto-detect)  
- **SDNQ_DEBUG_TRITON_AUTOTUNE**: Logs the Triton Autotune config pruning steps with debug loglevel.  
  Can be `0` or `1`. Default is `0`  
- **SDNQ_COMPILE_KWARGS**: A dict of kwargs to override the kwargs used on torch.compile for SDNQ.  
  `SDNQ_COMPILE_KWARGS` is an advanced option, don't touch this if you don't know exactly what you are doing.  
  Must be json string such as `{"fullgraph": true}`. Default is None (auto-detect)  
- **SDNQ_DEVICE**: A device to override the default SDNQ device detection.  
  Must be name of a torch.device such as `mps`. Default is None (auto-detect)  
- **SDNQ_DTYPE**: A dtype to override the default SDNQ dtype detection based on the detected device.  
  Must be name of a torch.dtype such as `bfloat16`. Default is None (auto-detect)  
