import torch

from ..common import inference_context


@inference_context()
def pack_uint15(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 16)
    packed_tensor = torch.stack(
        (
            torch.bitwise_left_shift(packed_tensor[:, 15], 1),
            torch.bitwise_left_shift(packed_tensor[:, 15], 2),
            torch.bitwise_left_shift(packed_tensor[:, 15], 3),
            torch.bitwise_left_shift(packed_tensor[:, 15], 4),
            torch.bitwise_left_shift(packed_tensor[:, 15], 5),
            torch.bitwise_left_shift(packed_tensor[:, 15], 6),
            torch.bitwise_left_shift(packed_tensor[:, 15], 7),
            torch.bitwise_left_shift(packed_tensor[:, 15], 8),
            torch.bitwise_left_shift(packed_tensor[:, 15], 9),
            torch.bitwise_left_shift(packed_tensor[:, 15], 10),
            torch.bitwise_left_shift(packed_tensor[:, 15], 11),
            torch.bitwise_left_shift(packed_tensor[:, 15], 12),
            torch.bitwise_left_shift(packed_tensor[:, 15], 13),
            torch.bitwise_left_shift(packed_tensor[:, 15], 14),
            torch.bitwise_left_shift(packed_tensor[:, 15], 15),
        ),
        dim=-1
    ).bitwise_and_(32768).bitwise_or_(packed_tensor[:, :15])
    return packed_tensor


@inference_context()
def pack_uint14(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.stack(
        (
            torch.bitwise_left_shift(packed_tensor[:, 7], 2),
            torch.bitwise_left_shift(packed_tensor[:, 7], 4),
            torch.bitwise_left_shift(packed_tensor[:, 7], 6),
            torch.bitwise_left_shift(packed_tensor[:, 7], 8),
            torch.bitwise_left_shift(packed_tensor[:, 7], 10),
            torch.bitwise_left_shift(packed_tensor[:, 7], 12),
            torch.bitwise_left_shift(packed_tensor[:, 7], 14),
        ),
        dim=-1
    ).bitwise_and_(49152).bitwise_or_(packed_tensor[:, :7])
    return packed_tensor


@inference_context()
def pack_uint13(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 16)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 13:], 13),
            torch.bitwise_left_shift(packed_tensor[:, 13:], 10),
            torch.bitwise_left_shift(packed_tensor[:, 13:], 7),
            torch.bitwise_left_shift(packed_tensor[:, 13:], 4),
            torch.bitwise_left_shift(packed_tensor[:, 13], 1).bitwise_and_(8192).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 14], 2).bitwise_and_(16384)
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 15], 3).bitwise_and_(32768)
            ).unsqueeze(-1),
        ),
        dim=-1,
    ).bitwise_and_(57344).bitwise_or_(packed_tensor[:, :13])
    return packed_tensor


@inference_context()
def pack_uint12(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 4)
    packed_tensor = torch.stack(
        (
            torch.bitwise_left_shift(packed_tensor[:, 3], 4),
            torch.bitwise_left_shift(packed_tensor[:, 3], 8),
            torch.bitwise_left_shift(packed_tensor[:, 3], 12),
        ),
        dim=-1,
    ).bitwise_and_(61440).bitwise_or_(packed_tensor[:, :3])
    return packed_tensor


@inference_context()
def pack_uint11(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 16)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 8:], 11).bitwise_or_(packed_tensor[:, :8]),
            torch.cat(
                (
                    torch.bitwise_left_shift(packed_tensor[:, 14:], 7).bitwise_and_(-4096),
                    torch.bitwise_left_shift(packed_tensor[:, 14], 3).bitwise_and_(12288).bitwise_or_(
                        torch.bitwise_left_shift(packed_tensor[:, 15], 5).bitwise_and_(-16384)
                    ).unsqueeze(-1),
                ),
                dim=-1,
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 8:11], 5).bitwise_and_(63),
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 11:14], 1).bitwise_and_(4032),
            ),
        ),
        dim=-1,
    )
    return packed_tensor


@inference_context()
def pack_uint10(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 5:8], 10).bitwise_or_(packed_tensor[:, :3]),
            torch.stack(
                (
                    torch.bitwise_left_shift(packed_tensor[:, 7], 6),
                    torch.bitwise_left_shift(packed_tensor[:, 7], 8),
                ),
                dim=-1,
            ).bitwise_and_(49152).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 5:7], 4).bitwise_and_(15360)
            ).bitwise_or_(packed_tensor[:, 3:5]),
        ),
        dim=-1
    )
    return packed_tensor


@inference_context()
def pack_uint9(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 16)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 8:], 9).bitwise_or_(packed_tensor[:, :8]),
            torch.bitwise_right_shift(packed_tensor[:, 8], 7).bitwise_and_(3).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 9], 5).bitwise_and_(12),
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 10], 3).bitwise_and_(48),
            ).bitwise_or_(
                torch.bitwise_right_shift(packed_tensor[:, 11], 1).bitwise_and_(192),
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 12], 1).bitwise_and_(768),
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 13], 3).bitwise_and_(3072),
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 14], 5).bitwise_and_(12288),
            ).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 15], 7).bitwise_and_(49152),
            ).unsqueeze(-1),
        ),
        dim=-1,
    )
    return packed_tensor


@inference_context()
def pack_uint7(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.stack(
        (
            torch.bitwise_left_shift(packed_tensor[:, 7], 1),
            torch.bitwise_left_shift(packed_tensor[:, 7], 2),
            torch.bitwise_left_shift(packed_tensor[:, 7], 3),
            torch.bitwise_left_shift(packed_tensor[:, 7], 4),
            torch.bitwise_left_shift(packed_tensor[:, 7], 5),
            torch.bitwise_left_shift(packed_tensor[:, 7], 6),
            torch.bitwise_left_shift(packed_tensor[:, 7], 7),
        ),
        dim=-1,
    ).bitwise_and_(128).bitwise_or_(packed_tensor[:, :7])
    return packed_tensor


@inference_context()
def pack_uint6(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 4)
    packed_tensor = torch.stack(
        (
            torch.bitwise_left_shift(packed_tensor[:, 3], 2),
            torch.bitwise_left_shift(packed_tensor[:, 3], 4),
            torch.bitwise_left_shift(packed_tensor[:, 3], 6),
        ),
        dim=-1,
    ).bitwise_and_(192).bitwise_or_(packed_tensor[:, :3])
    return packed_tensor


@inference_context()
def pack_uint5(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 5:8], 5).bitwise_or_(packed_tensor[:, :3]),
            torch.bitwise_left_shift(packed_tensor[:, 5:7], 2).bitwise_and_(96).bitwise_or_(
                torch.stack(
                    (
                        torch.bitwise_left_shift(packed_tensor[:, 7], 3),
                        torch.bitwise_left_shift(packed_tensor[:, 7], 4),
                    ),
                    dim=-1,
                ).bitwise_and_(128)
            ).bitwise_or_(packed_tensor[:, 3:5]),
        ),
        dim=-1
    )
    return packed_tensor


@inference_context()
def pack_uint4(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 2)
    packed_tensor = torch.bitwise_left_shift(packed_tensor[:, 1], 4).bitwise_or_(packed_tensor[:, 0])
    return packed_tensor


@inference_context()
def pack_uint3(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.cat(
        (
            torch.bitwise_left_shift(packed_tensor[:, 6:8], 6),
            torch.bitwise_left_shift(packed_tensor[:, 6], 4).bitwise_and_(64).bitwise_or_(
                torch.bitwise_left_shift(packed_tensor[:, 7], 5).bitwise_and_(128)
            ).unsqueeze(-1),
        ),
        dim=-1,
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 3:6], 3)
    ).bitwise_or_(packed_tensor[:, :3])
    return packed_tensor


@inference_context()
def pack_uint2(tensor: torch.ByteTensor) -> torch.ByteTensor:
    packed_tensor = tensor.contiguous().view(-1, 4)
    packed_tensor = torch.bitwise_left_shift(packed_tensor[:, 1], 2).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 2], 4)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 3], 6)
    ).bitwise_or_(packed_tensor[:, 0])
    return packed_tensor


@inference_context()
def pack_uint1(tensor: torch.Tensor) -> torch.Tensor:
    packed_tensor = tensor.contiguous().view(-1, 8)
    packed_tensor = torch.bitwise_left_shift(packed_tensor[:, 1], 1).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 2], 2)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 3], 3)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 4], 4)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 5], 5)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 6], 6)
    ).bitwise_or_(
        torch.bitwise_left_shift(packed_tensor[:, 7], 7)
    ).bitwise_or_(packed_tensor[:, 0])
    return packed_tensor
