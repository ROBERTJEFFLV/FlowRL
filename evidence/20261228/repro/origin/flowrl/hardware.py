"""Strict device selection for FlowRL. Explicit CUDA requests never become CPU runs."""

import importlib.metadata as md
import re
from contextlib import contextmanager
from threading import Lock

import torch


CUDA_TORCH = "2.11.0+cu128"
CUDA_VISION = "0.26.0+cu128"

# The cuDNN setting is process-wide. Overlapping editor runs can finish
# in either order, so only the last one restores the caller's precision.
_conv_lock = Lock()
_conv_users = 0
_previous_conv_precision = None


@contextmanager
def cuda_image_precision():
    """Limit convolution rounding differences between collection and PPO replay."""
    global _conv_users, _previous_conv_precision
    conv = torch.backends.cudnn.conv
    with _conv_lock:
        if not _conv_users:
            _previous_conv_precision = conv.fp32_precision
            conv.fp32_precision = "ieee"
        _conv_users += 1
    try:
        yield conv.fp32_precision
    finally:
        with _conv_lock:
            _conv_users -= 1
            if not _conv_users:
                conv.fp32_precision = _previous_conv_precision


def _cuda_smoke(device):
    """Exercise actual GEMM, autograd and synchronization on the requested index."""
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        x = torch.ones((8, 8), dtype=torch.float32, device=device, requires_grad=True)
        loss = (x @ x).sum()
        loss.backward()
        torch.cuda.synchronize(device)
        if x.grad is None or x.grad.device != device or loss.device != device:
            raise RuntimeError("CUDA operation or gradient is on the wrong device")
        if loss.item() != 512 or not torch.equal(x.grad, torch.full_like(x, 16)):
            raise RuntimeError("CUDA produced incorrect matrix product or gradient")


def check_device(device: str) -> dict:
    """Return JSON-ready evidence, including the resolved local CUDA index."""
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise RuntimeError("Invalid FlowRL device. Use cpu, cuda, or cuda:N.")
    try:
        vision = md.version("torchvision")
    except md.PackageNotFoundError:
        vision = None
    result = dict(
        requested_device=device,
        device=device,
        torch=str(torch.__version__),
        torchvision=vision,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        gpu_count=torch.cuda.device_count(),
        gpu_name=None,
        cuda_smoke=False,
    )
    if device == "cpu":
        return result
    if (result["torch"], vision, torch.version.cuda) != (
        CUDA_TORCH,
        CUDA_VISION,
        "12.8",
    ):
        raise RuntimeError(
            f"CUDA profile requires torch=={CUDA_TORCH}, torchvision=={CUDA_VISION} "
            f"and CUDA runtime 12.8. Found torch={torch.__version__}, "
            f"torchvision={vision}, runtime={torch.version.cuda}. Check the active interpreter."
        )
    if not result["cuda_available"] or not result["gpu_count"]:
        raise RuntimeError(
            "CUDA is unavailable. Check the NVIDIA driver and visible GPUs in this process."
        )
    index = (
        torch.cuda.current_device() if device == "cuda" else int(device.split(":")[1])
    )
    if index >= result["gpu_count"]:
        raise RuntimeError(
            f"CUDA device {device} is out of range. Visible GPU count: {result['gpu_count']}."
        )
    chosen = torch.device("cuda", index)
    try:
        _cuda_smoke(chosen)
        result.update(
            device=str(chosen),
            gpu_name=torch.cuda.get_device_name(index),
            compute_capability=list(torch.cuda.get_device_capability(index)),
            cuda_smoke=True,
        )
    except Exception as exc:
        raise RuntimeError(f"CUDA probe failed on {chosen}: {exc}") from exc
    return result


def verify_placement(tensors, device, label):
    actual = sorted({str(t.device) for t in tensors if t is not None})
    if actual and actual != [device]:
        raise RuntimeError(
            f"{label} device mismatch. Expected {device}, found {actual}"
        )
    return actual
