"""
Cleaning up a phone recording of a voice before it is copied.

Tested on 2026-11-30 against Sidon, UniPASE, LavaSR and chains of them, by the
voice swap each produced (Seed-VC v2 and Vevo2, three seeds, four simulated
phone clips — AMR codec and a noisy, echoey phone mic — plus a real AMR voice
message). Two came out ahead:

- "light": ClearerVoice's MossFormer2 SE 48K. A mask on the recording itself,
  so it never invents a voice: the best average likeness (0.46 against 0.40
  raw), but a thin phone sound stays thin.
- "repair": the same, then Sidon v0.1, which rebuilds the voice at 48 kHz from
  w2v-BERT features. As good on average (0.45) and the only one that held up
  on the worst clip (0.42 where the raw clip gave 0.10).

UniPASE was best with Seed-VC and turned Vevo2's output into someone else, so
it is not offered. Both modes return 48 kHz mono.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .engines import DEVICE, VENDOR

SR = 48000
_cv = None
CV_ARGS = SimpleNamespace(sampling_rate=48000, win_type="hamming", win_len=1920, win_inc=384, fft_len=1920,
                          num_mels=60, one_time_decode_length=20, decode_window=4)
MAX_WAV_VALUE = 32768.0


def _clearvoice():
    global _cv
    if _cv is None:
        if VENDOR not in sys.path:
            sys.path.insert(0, VENDOR)
        from huggingface_hub import hf_hub_download
        from clearvoice_se.mossformer2_se_wrapper import MossFormer2_SE_48K

        path = hf_hub_download("alibabasglab/MossFormer2_SE_48K", "last_best_checkpoint.pt", cache_dir=os.environ.get("SORANT_VOICE_HF"))
        model = MossFormer2_SE_48K(CV_ARGS).model
        ckpt = torch.load(path, map_location="cpu")
        pretrained = ckpt.get("model", ckpt)
        state = model.state_dict()
        for key in state:
            for cand in (key, key.replace("module.", ""), "module." + key):
                if cand in pretrained and state[key].shape == pretrained[cand].shape:
                    state[key] = pretrained[cand]
                    break
        model.load_state_dict(state)
        _cv = model.to(DEVICE).eval()
    return _cv


def _stft(x):
    window = torch.hamming_window(CV_ARGS.win_len, periodic=False).to(x.device)
    return torch.view_as_real(torch.stft(x, CV_ARGS.fft_len, CV_ARGS.win_inc, CV_ARGS.win_len, window=window, center=False, return_complex=True))


def _istft(spec, length):
    window = torch.hamming_window(CV_ARGS.win_len, periodic=False).to(spec.device)
    return torch.istft(spec, CV_ARGS.fft_len, CV_ARGS.win_inc, CV_ARGS.win_len, window=window, center=False, length=length)


def _features(audio):
    import torchaudio

    fb = torchaudio.compliance.kaldi.fbank(audio.unsqueeze(0), dither=1.0, frame_length=CV_ARGS.win_len / SR * 1000,
                                           frame_shift=CV_ARGS.win_inc / SR * 1000, num_mel_bins=CV_ARGS.num_mels,
                                           sample_frequency=SR, window_type=CV_ARGS.win_type)
    d1 = torchaudio.functional.compute_deltas(fb.T)
    d2 = torchaudio.functional.compute_deltas(d1)
    return torch.cat([fb, d1.T, d2.T], dim=1).unsqueeze(0)


@torch.no_grad()
def _mask(model, audio):
    """ClearerVoice's decode for one stretch: mask predicted from filterbanks, applied to the STFT."""
    mask = model(_features(audio).to(DEVICE))[-1].permute(2, 1, 0).float().cpu()
    spec = _stft(audio) * mask
    return _istft(torch.complex(spec[..., 0], spec[..., 1]), audio.shape[0])


@torch.no_grad()
def clearvoice(mono48):
    """ClearerVoice-Studio's MossFormer2_SE_48K decode, including its 4 s sliding window over 20 s."""
    model = _clearvoice()
    x = mono48.astype(np.float64) * MAX_WAV_VALUE
    n = x.shape[0]
    if n <= SR * CV_ARGS.one_time_decode_length:
        out = _mask(model, torch.from_numpy(x).float()).numpy()
        return (out[:n] / MAX_WAV_VALUE).astype(np.float32)
    window = SR * CV_ARGS.decode_window
    stride = int(window * 0.75)
    t = n
    if t < window + stride:
        x = np.concatenate([x, np.zeros(window + stride - t)])
    elif (t - window) % stride:
        x = np.concatenate([x, np.zeros(t - (t - window) // stride * stride)])
    audio = torch.from_numpy(x).float()
    t = audio.shape[0]
    out = torch.zeros(t)
    give_up = (window - stride) // 2
    i = 0
    while i + window <= t:
        seg = _mask(model, audio[i : i + window])
        if i == 0:
            out[: window - give_up] = seg[:-give_up]
        else:
            out[i + give_up : i + window - give_up] = seg[give_up:-give_up]
        i += stride
    return (out.numpy()[:n] / MAX_WAV_VALUE).astype(np.float32)


def sidon(mono48):
    if VENDOR not in sys.path:
        sys.path.insert(0, VENDOR)
    from sidon import sidon_restore

    if DEVICE.type != "cuda":
        raise RuntimeError("Repairing a recording needs an NVIDIA GPU (Sidon ships CUDA TorchScript).")
    y = sidon_restore.denoise_speech(torch.from_numpy(mono48[None].copy()), SR, device="cuda")
    return y[0].numpy().astype(np.float32)


def enhance(mono, sr, mode):
    """mono float32 at `sr` -> (48 kHz mono, 48000). Modes: "light", "repair"."""
    import librosa

    x = librosa.resample(mono, orig_sr=sr, target_sr=SR) if sr != SR else mono
    peak = float(np.abs(x).max()) or 1.0
    x = (x / peak * 0.9).astype(np.float32)
    x = clearvoice(x)
    if mode == "repair":
        x = sidon(x)
    elif mode != "light":
        raise ValueError(f"unknown clean-up {mode!r}")
    return x, SR


def polish_spans(voice, sr, spans, mode, pad=0.3, max_gain=4.0):
    """`voice` [channels, samples] at `sr` with each of `spans` ([[start, end], …]
    seconds; None for all of it) cleaned up by `enhance`, `pad` seconds either
    side for context, and brought back to the loudness it had inside the span.
    For a video model's voice once it is split from the background: on H3's
    takes of a 122 s clip, "repair" took listener-quality scores from 2.61 to
    3.26 (2026-12-07), likeness to the target 0.47 to 0.41, the words alike."""
    import librosa

    out = voice.copy()
    total = voice.shape[1]
    for a, b in spans if spans is not None else [[0.0, total / sr]]:
        s, e = max(0, int((float(a) - pad) * sr)), min(total, int((float(b) + pad) * sr))
        ia, ib = max(s, int(float(a) * sr)), min(e, int(float(b) * sr))
        if ib - ia < int(0.05 * sr):
            continue
        y, ysr = enhance(voice[:, s:e].mean(axis=0), sr, mode)
        if ysr != sr:
            y = librosa.resample(y, orig_sr=ysr, target_sr=sr)
        y = np.pad(y, (0, max(0, (e - s) - len(y))))[: e - s].astype(np.float32)
        was = float(np.sqrt(np.mean(voice[:, ia:ib] ** 2)))
        now = float(np.sqrt(np.mean(y[ia - s:ib - s] ** 2))) + 1e-9
        out[:, s:e] = y[None] * min(was / now, max_gain)
    return out
