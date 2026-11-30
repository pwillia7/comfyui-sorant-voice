"""
Voice from background: BS-RoFormer (Viperx, ep 317, SDR 12.97), run the way
python-audio-separator runs it — 8 s chunks (dim_t 801 at hop 441), 4 overlapping
windows per chunk under a Hamming window — so the stems match what the
2026-11-30 bake-off was tested on. Vocals are the model's one stem; the
background is the mix minus the vocals.
"""
import os

import numpy as np
import torch
from scipy import signal

from .engines import DEVICE, VENDOR

REPO = "1Mohammad/model_bs_roformer"
CHECKPOINT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
SR = 44100

# model_bs_roformer_ep_317_sdr_12.9755.yaml, `model:` section.
CONFIG = dict(
    dim=512, depth=12, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
    freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
    dim_head=64, heads=8, attn_dropout=0.1, ff_dropout=0.1, flash_attn=True, dim_freqs_in=1025,
    stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048, stft_normalized=False,
    mask_estimator_depth=2, multi_stft_resolution_loss_weight=1.0,
    multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256), multi_stft_hop_size=147,
    multi_stft_normalized=False,
)
DIM_T = 801
OVERLAP = 4

_model = None


def _load():
    global _model
    if _model is None:
        import sys

        if VENDOR not in sys.path:
            sys.path.insert(0, VENDOR)
        from huggingface_hub import hf_hub_download
        from roformer.bs_roformer import BSRoformer

        path = hf_hub_download(REPO, CHECKPOINT, cache_dir=os.environ.get("SORANT_VOICE_HF"))
        model = BSRoformer(**CONFIG)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        _model = model.to(DEVICE).eval()
    return _model


@torch.no_grad()
def separate(mix: np.ndarray, progress=None):
    """mix: float32 [2, T] at 44.1 kHz. Returns (vocals, background), same shape."""
    model = _load()
    mix_t = torch.tensor(mix, dtype=torch.float32)
    chunk = CONFIG["stft_hop_length"] * (DIM_T - 1)
    step = chunk // OVERLAP
    window = torch.tensor(signal.windows.hamming(chunk), dtype=torch.float32)
    total = mix_t.shape[1]
    result = torch.zeros_like(mix_t)
    counter = torch.zeros_like(mix_t)
    starts = []
    for offset in range(0, total, step):
        if offset + chunk >= total:
            tail = max(total - chunk, 0)
            if not starts or starts[-1] != tail:
                starts.append(tail)
            break
        starts.append(offset)
    for i, start in enumerate(starts):
        part = mix_t[:, start : start + chunk]
        length = part.shape[-1]
        out = model(part.unsqueeze(0).to(DEVICE))[0].float().cpu()
        if out.dim() == 3:
            out = out[0]
        n = min(length, out.shape[-1], window.shape[0])
        result[..., start : start + n] += out[..., :n] * window[:n]
        counter[..., start : start + n] += window[:n]
        if progress:
            progress(i + 1, len(starts))
    vocals = (result / counter.clamp(min=1e-10)).numpy()
    return vocals, mix - vocals
