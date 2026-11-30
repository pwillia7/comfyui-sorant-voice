# Two helpers from audio-separator's uvr_lib_v5/device_utils.py, trimmed: this pack runs on CUDA or CPU.
import torch as _torch
from contextlib import nullcontext as _nullcontext


def autocast_disabled(device):
    try:
        return _torch.autocast(device_type=device.type, enabled=False)
    except Exception:
        return _nullcontext()


def should_fallback_to_cpu_for_complex_ops(device):
    return False
