"""
Choosing the best of several takes of a converted stretch.

The engines start from random noise, so the same line comes out a little
different each time, and now and then clearly worse: a mumbled word, a voice
that drifts toward someone else. Making a few takes and keeping the best one
trims those off. Each take is scored on two things:

- the words: Whisper-small's encoder run on the source and on the take, frame
  by frame (the timing is the source's, so the frames line up), averaged over
  the chosen stretches. A garbled word moves its frames away from the source's.
- the voice: WeSpeaker's embedding of the take against the voice clip's.

Takes are ranked on each and the best summed rank wins, words breaking a tie.
"""
import numpy as np
import torch

from .speakers import _embed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_whisper = None


def _encoder():
    global _whisper
    if _whisper is None:
        from transformers import AutoFeatureExtractor, WhisperModel

        m = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=torch.float16)
        enc = m.encoder.to(DEVICE).eval()
        del m
        _whisper = (enc, AutoFeatureExtractor.from_pretrained("openai/whisper-small"))
    return _whisper


@torch.no_grad()
def content(wave16):
    """[frames, dim] at 50 frames a second, for up to 30 s."""
    enc, fx = _encoder()
    x = fx([wave16[: 16000 * 30]], return_tensors="pt", sampling_rate=16000).input_features.to(DEVICE, torch.float16)
    h = enc(x).last_hidden_state[0].float()
    h = h[: len(wave16) // 320 + 1]
    return torch.nn.functional.normalize(h, dim=-1)


def pick(source16, takes16, inner_frames, ref_emb):
    """inner_frames: (a, b) frame ranges of the chosen stretches inside the
    region. Returns (index of the best take, [scores])."""
    src = content(source16)
    rows = []
    for t in takes16:
        c = content(t)
        n = min(len(src), len(c))
        sims = (src[:n] * c[:n]).sum(-1).cpu().numpy()
        keep = np.concatenate([sims[a:b] for a, b in inner_frames if b > a] or [sims])
        rows.append((float(keep.mean()), float(_embed(t) @ ref_emb)))
    words = np.array([r[0] for r in rows])
    voice = np.array([r[1] for r in rows])
    rank = (-words).argsort().argsort() + (-voice).argsort().argsort()
    best = min(range(len(rows)), key=lambda i: (rank[i], -words[i]))
    return best, [{"words": round(w, 4), "voice": round(v, 4)} for w, v in rows]
