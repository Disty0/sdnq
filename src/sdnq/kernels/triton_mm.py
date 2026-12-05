import torch
from ..common import logger
from .triton_scaled_mm import sdnq_scaled_mm

logger.warning("sdnq_triton_mm is deprecated. Use sdnq_scaled_mm instead.")
sdnq_triton_mm = sdnq_scaled_mm
