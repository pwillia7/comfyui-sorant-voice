"""
Getting the voice clip ready to be copied.

The engines use the clip as a prompt: Seed-VC puts it in front of the speech it
is converting, in a working space of 30 s (v1) that the clip and the speech
share. Pauses in the clip take up that space and carry nothing of the voice,
so they are cut, leaving a short breath between phrases. A clip with more
speech than MAX_SECONDS is cut to the stretch that sounds most like the whole
clip, rather than always its first seconds.
"""
import numpy as np
import soundfile as sf

from .speakers import _embed, speech_regions

MAX_SECONDS = 20.0
PAD = 0.08
GAP = 0.12


def _resample(x, a, b):
    if a == b:
        return x
    import librosa

    return librosa.resample(x, orig_sr=a, target_sr=b)


def prepare(path, out_path, max_seconds=MAX_SECONDS):
    """Writes the trimmed clip to out_path; returns {seconds_in, seconds_out}."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    regions = speech_regions(_resample(mono, sr, 16000), 16000, min_gap=0.25, min_len=0.15)
    if not regions:
        sf.write(out_path, mono, sr, subtype="FLOAT")
        return {"seconds_in": round(len(mono) / sr, 2), "seconds_out": round(len(mono) / sr, 2)}
    gap = np.zeros(int(GAP * sr), np.float32)
    parts = []
    for s, e in regions:
        a, b = max(0, int((s - PAD) * sr)), min(len(mono), int((e + PAD) * sr))
        piece = mono[a:b].copy()
        f = min(int(0.01 * sr), len(piece) // 2)
        if f > 0:
            piece[:f] *= np.linspace(0, 1, f)
            piece[-f:] *= np.linspace(1, 0, f)
        parts += [piece, gap]
    speech = np.concatenate(parts[:-1])
    n = int(max_seconds * sr)
    if len(speech) > n:
        whole = _embed(_resample(speech, sr, 16000))
        hop = sr
        best, best_at = -2.0, 0
        for at in range(0, len(speech) - n + 1, hop):
            sim = float(_embed(_resample(speech[at : at + n], sr, 16000)) @ whole)
            if sim > best:
                best, best_at = sim, at
        speech = speech[best_at : best_at + n]
    sf.write(out_path, speech, sr, subtype="FLOAT")
    return {"seconds_in": round(len(mono) / sr, 2), "seconds_out": round(len(speech) / sr, 2)}
