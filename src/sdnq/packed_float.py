import torch

from .common import dtype_dict, inference_context
from .packed_int import pack_int, unpack_int


float_bits_to_uint_dict = {
    1: "uint1",
    2: "uint2",
    3: "uint3",
    4: "uint4",
    5: "uint5",
    6: "uint6",
    7: "uint7",
    9: "uint9",
    10: "uint10",
    11: "uint11",
    12: "uint12",
    13: "uint13",
    14: "uint14",
    15: "uint15",
}


@inference_context()
def pack_float(x: torch.FloatTensor, weights_dtype: str) -> torch.Tensor:
    exponent_bits = dtype_dict[weights_dtype]["exponent"]
    mantissa_bits = dtype_dict[weights_dtype]["mantissa"]
    total_bits = dtype_dict[weights_dtype]["num_bits"]

    sign_mask = 1 << (total_bits-1)
    if not dtype_dict[weights_dtype]["is_unsigned"]:
        sign_mask += 1 << (total_bits-2)

    mantissa_difference = 23 - mantissa_bits
    exponent_difference = 8 - exponent_bits
    mantissa_mask = 1 << mantissa_difference

    x = x.to(dtype=torch.float32).view(torch.int32)
    x = torch.where(
        torch.gt(
            torch.bitwise_and(x, -(1 << (mantissa_difference-4)) & ~(-mantissa_mask)),
            (1 << (mantissa_difference-1)),
        ),
        torch.add(x, mantissa_mask),
        x,
    )

    if exponent_bits < 8:
        min_normal = 2.0 ** (2 - (1 << (exponent_bits - 1)))
        x_f32_abs = x.view(dtype=torch.float32).abs()
        is_subnormal = torch.lt(x_f32_abs, min_normal)
        x = torch.where(
            is_subnormal,
            torch.bitwise_and(x, -2147483648).bitwise_or_(
                x_f32_abs.mul_((1 << mantissa_bits) / min_normal).round_().to(torch.int32).bitwise_left_shift_(mantissa_difference)
            ),
            x,
        )
        del x_f32_abs, is_subnormal

    x = x.bitwise_right_shift_(mantissa_difference)
    x = torch.bitwise_right_shift(x, exponent_difference).bitwise_and_(sign_mask).bitwise_or_(
        torch.bitwise_and(x, ~sign_mask)
    ).bitwise_and_(~(-(1 << total_bits))).view(torch.uint32)

    if total_bits not in {8, 16}:
        x = pack_int(x, float_bits_to_uint_dict[total_bits])
    else:
        x = x.to(dtype=dtype_dict[weights_dtype]["storage_dtype"])

    return x


@inference_context()
def unpack_float(x: torch.Tensor, weights_dtype: str, shape: torch.Size) -> torch.FloatTensor:
    exponent_bits = dtype_dict[weights_dtype]["exponent"]
    mantissa_bits = dtype_dict[weights_dtype]["mantissa"]
    total_bits = dtype_dict[weights_dtype]["num_bits"]

    sign_mask = 1 << (total_bits-1)
    if not dtype_dict[weights_dtype]["is_unsigned"]:
        sign_mask += 1 << (total_bits-2)

    mantissa_difference = 23 - mantissa_bits
    exponent_difference = 8 - exponent_bits

    if total_bits not in {8, 16}:
        x = unpack_int(x, float_bits_to_uint_dict[total_bits], shape).to(dtype=torch.uint32)
    else:
        if x.dtype != torch.uint32:
            x = x.to(dtype=torch.uint32)
        else:
            x = x.clone()

    x = x.view(torch.int32)
    x = torch.bitwise_and(x, sign_mask).bitwise_left_shift_(exponent_difference).bitwise_or_(x.bitwise_and_(~sign_mask)).bitwise_left_shift_(mantissa_difference)
    x = x.bitwise_or_(torch.bitwise_not(x).bitwise_and_(1073741824).neg_().bitwise_right_shift_(exponent_difference).bitwise_and_(1065353216))

    overflow_mask = (~(-(1 << (22 + exponent_bits))) | 1090519039)
    x = torch.where(torch.bitwise_and(x, overflow_mask).to(dtype=torch.bool), x, 0).view(torch.float32)
    if exponent_bits < 8:
        min_normal = 2.0 ** (2 - (1 << (exponent_bits - 1)))
        x = torch.where(torch.lt(x.abs(), min_normal), torch.sign(x).mul_(-min_normal).add_(x, alpha=2.0), x)
    return x
