import torch

from ..common import inference_context


@inference_context()
def unpack_uint15(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :15], 32767),
            torch.bitwise_right_shift(packed_tensor[:, 0], 1).bitwise_and_(16384).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 1], 2).bitwise_and_(8192)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 2], 3).bitwise_and_(4096)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 3], 4).bitwise_and_(2048)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 4], 5).bitwise_and_(1024)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 5], 6).bitwise_and_(512)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 6], 7).bitwise_and_(256)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 7], 8).bitwise_and_(128)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 8], 9).bitwise_and_(64)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 9], 10).bitwise_and_(32)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 10], 11).bitwise_and_(16)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 11], 12).bitwise_and_(8)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 12], 13).bitwise_and_(4)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 13], 14).bitwise_and_(2)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 14], 15).bitwise_and_(1)
            ).unsqueeze(-1),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint14(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :7], 16383),
            torch.bitwise_right_shift(packed_tensor[:, 0], 2).bitwise_and_(12288).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 1], 4).bitwise_and_(3072)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 2], 6).bitwise_and_(768)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 3], 8).bitwise_and_(192)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 4], 10).bitwise_and_(48)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 5], 12).bitwise_and_(12)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 6], 14).bitwise_and_(3)
            ).unsqueeze(-1)
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint13(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :13], 8191),
            torch.stack(
                (
                    torch.bitwise_right_shift(packed_tensor[:, 12], 1),
                    torch.bitwise_right_shift(packed_tensor[:, 12], 2),
                    torch.bitwise_right_shift(packed_tensor[:, 12], 3),
                ),
                dim=-1,
            ).bitwise_and_(4096).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, :3], 13).bitwise_and_(7)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 3:6], 10).bitwise_and_(56)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 6:9], 7).bitwise_and_(448)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 9:12], 4).bitwise_and_(3584)
            ),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint12(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :3], 4095),
            torch.bitwise_right_shift(packed_tensor[:, 0], 4).bitwise_and_(3840).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 1], 8).bitwise_and_(240)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 2], 12).bitwise_and_(15)
            ).unsqueeze(-1)
        ),
        dim=-1
    ).view(shape)
    return result


@inference_context()
def unpack_uint11(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :8], 2047),
            torch.cat(
                (
                    torch.bitwise_left_shift(packed_tensor[:, 8:], 5),
                    torch.bitwise_right_shift(packed_tensor[:, 8:], 1),
                    torch.stack(
                        (
                            torch.bitwise_right_shift(packed_tensor[:, 10], 3),
                            torch.bitwise_right_shift(packed_tensor[:, 10], 5),
                        ),
                        dim=-1,
                    ).bitwise_and_(1536).bitwise_or_(
                        torch.bitwise_right_shift(packed_tensor[:, 8:10], 7).bitwise_and_(480)
                    ),
                ),
                dim=-1,
            ).bitwise_and_(2016).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, :8], 11).bitwise_and_(31)
            ),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint10(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result_bitwise_right_shift = torch.bitwise_and(torch.bitwise_right_shift(packed_tensor[:, :3], 10), 63)
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :5], 1023),
            torch.bitwise_right_shift(packed_tensor[:, 3:5], 4).bitwise_and_(960).bitwise_or_(
                result_bitwise_right_shift[:, :2]
            ),
            torch.bitwise_right_shift(packed_tensor[:, 3], 6).bitwise_and_(768).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 4], 8).bitwise_and_(192)
            ).bitwise_or_(result_bitwise_right_shift[:, 2]).unsqueeze(-1),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint9(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :8], 511),
            torch.stack(
                (
                    torch.bitwise_left_shift(packed_tensor[:, 8], 7),
                    torch.bitwise_left_shift(packed_tensor[:, 8], 5),
                    torch.bitwise_left_shift(packed_tensor[:, 8], 3),
                    torch.bitwise_left_shift(packed_tensor[:, 8], 1),
                    torch.bitwise_right_shift(packed_tensor[:, 8], 1),
                    torch.bitwise_right_shift(packed_tensor[:, 8], 3),
                    torch.bitwise_right_shift(packed_tensor[:, 8], 5),
                    torch.bitwise_right_shift(packed_tensor[:, 8], 7),
                ),
                dim=-1,
            ).bitwise_and_(384).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, :8], 9).bitwise_and_(127)
            ),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint7(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :7], 127),
            torch.bitwise_right_shift(packed_tensor[:, 0], 1).bitwise_and_(64).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 1], 2).bitwise_and_(32)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 2], 3).bitwise_and_(16)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 3], 4).bitwise_and_(8)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 4], 5).bitwise_and_(4)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 5], 6).bitwise_and_(2)
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 6], 7)
            ).unsqueeze(-1),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint6(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :3], 63),
            torch.bitwise_right_shift(packed_tensor[:, 0], 2).bitwise_and_(48).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 1], 4).bitwise_and_(12)
            ).bitwise_or_(torch.bitwise_right_shift(packed_tensor[:, 2], 6)).unsqueeze(-1),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint5(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result_bitwise_right_shift = torch.bitwise_right_shift(packed_tensor[:, :3], 5)
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :5], 31),
            torch.bitwise_right_shift(packed_tensor[:, 3:5], 2).bitwise_and_(24).bitwise_or_(result_bitwise_right_shift[:, :2]),
            torch.bitwise_right_shift(packed_tensor[:, 3], 3).bitwise_and_(16).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 4], 4).bitwise_and_(8)
            ).bitwise_or_(result_bitwise_right_shift[:, 2]).unsqueeze(-1),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint4(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result = torch.stack((torch.bitwise_and(packed_tensor, 15), torch.bitwise_right_shift(packed_tensor, 4)), dim=-1).view(shape)
    return result


@inference_context()
def unpack_uint3(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result = torch.cat(
        (
            torch.bitwise_and(packed_tensor[:, :3], 7),
            torch.bitwise_right_shift(packed_tensor[:, :3], 3).bitwise_and_(7),
            torch.bitwise_right_shift(packed_tensor[:, :2], 6).bitwise_or_(
                torch.stack(
                    (
                        torch.bitwise_right_shift(packed_tensor[:, 2], 4),
                        torch.bitwise_right_shift(packed_tensor[:, 2], 5),
                    ),
                    dim=-1,
                ).bitwise_and_(4),
            ),
        ),
        dim=-1,
    ).view(shape)
    return result


@inference_context()
def unpack_uint2(packed_tensor: torch.ByteTensor, shape: torch.Size) -> torch.ByteTensor:
    result = torch.stack(
        (
            packed_tensor,
            torch.bitwise_right_shift(packed_tensor, 2),
            torch.bitwise_right_shift(packed_tensor, 4),
            torch.bitwise_right_shift(packed_tensor, 6),
        ),
        dim=-1,
    ).bitwise_and_(3).view(shape)
    return result


@inference_context()
def unpack_uint1(packed_tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    result = torch.stack(
        (
            packed_tensor,
            torch.bitwise_right_shift(packed_tensor, 1),
            torch.bitwise_right_shift(packed_tensor, 2),
            torch.bitwise_right_shift(packed_tensor, 3),
            torch.bitwise_right_shift(packed_tensor, 4),
            torch.bitwise_right_shift(packed_tensor, 5),
            torch.bitwise_right_shift(packed_tensor, 6),
            torch.bitwise_right_shift(packed_tensor, 7),
        ),
        dim=-1,
    ).bitwise_and_(1).view(shape)
    return result
