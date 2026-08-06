"""Hardware acceleration: device selection and optional RAPIDS/cuGraph support.

Everything in this package degrades gracefully: on a machine without CUDA or
without RAPIDS installed, every probe returns a truthful "not available" and the
pipeline runs on CPU exactly as before. Nothing imports cugraph at module load.
"""

from tfgnn.accel.device import describe_device, pick_device
from tfgnn.accel.cugraph_support import cugraph_capabilities

__all__ = ["pick_device", "describe_device", "cugraph_capabilities"]
