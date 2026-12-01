"""
Converting only some stretches of a voice track and putting them back.

Spans are what the person chose: [start, end] seconds of the stretches to give
the new voice. Everything outside them stays the original voice, so a second
speaker can be done in a second run on the result. With no spans, every stretch
of speech is converted.

Spans within 6 s of each other are converted together as one region, with 3 s
of the track either side as context; only the spans themselves are spliced
back, each faded in and out over 40 ms, and matched to the original span's
loudness so the mix with the background stays where it was.

The context is what keeps the words: these models read speech through
Whisper-style content features, which need speech around a word to hear it. The
first version gave each region 0.3 s, and a two-person clip whose chosen lines
were mostly under a second came back garbled. On that clip (2026-11-30) 3 s
halved Whisper's word error, Seed-VC v1 15.9% -> 8.7%, v2 17.4% -> 10.1%; 8 s
and the whole track at once were no better for Seed-VC, and worse for Vevo2,
which fell apart on a 70 s pass.

`polish` runs the clean-up (enhance.py) on each converted region before it is
spliced, so only the new voice is touched: "repair" rebuilds it at 48 kHz with
Sidon, which on the same clip took UTMOS from 2.35 to 2.65 (Seed-VC v1) and 2.7
to 3.2 (v2), the vocoder's roughness gone, at a little likeness for v1.

The reference is trimmed first (reference.py). On a shouted two-person argument
that took Seed-VC v1's word error from 31% to 21% over five seeds, and a 42 s
voice message ran in 14 s instead of 23. `takes` > 1 makes several versions of
each region and keeps the best (takes.py); at 3 it was 2-3x slower and not
reliably better, so it defaults to 1. `seed` makes a run repeatable.
"""
import os
import tempfile

import numpy as np
import soundfile as sf

from .speakers import speech_regions

JOIN_GAP = 6.0
CONTEXT = 3.0
MAX_REGION = 25.0
FADE = 0.04


def normalize_spans(spans, duration):
    out = []
    for s, e in spans or []:
        s, e = max(0.0, float(s)), min(duration, float(e))
        if e - s >= 0.05:
            out.append([s, e])
    out.sort()
    merged = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def plan_regions(spans, duration):
    """Group spans into regions to convert: [(region_start, region_end, [spans])]."""
    regions = []
    for s, e in spans:
        if regions and s - regions[-1][1] < JOIN_GAP and e - regions[-1][0] <= MAX_REGION:
            regions[-1][1] = e
            regions[-1][2].append([s, e])
        else:
            regions.append([s, e, [[s, e]]])
    out = []
    for s, e, inner in regions:
        # A single span longer than the model's window is cut into pieces.
        if e - s > MAX_REGION:
            t = s
            while t < e:
                u = min(e, t + MAX_REGION)
                out.append((max(0.0, t - CONTEXT), min(duration, u + CONTEXT), [[t, u]]))
                t = u
        else:
            out.append((max(0.0, s - CONTEXT), min(duration, e + CONTEXT), inner))
    return out


def _fit(x, n):
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def _resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x
    import librosa

    return librosa.resample(x, orig_sr=sr_from, target_sr=sr_to)


def convert_spans(vocals, sr, ref_path, engine, spans=None, params=None, progress=None, polish="off", takes=1, seed=None, prepare_ref=True, log=None):
    """vocals: float32 [C, T] at `sr`. Returns a new [C, T] array.

    takes: how many versions of each region to make, keeping the best
    (takes.py). seed: fixes the engines' random noise, so the same input gives
    the same output; region i, take k uses seed + 1000 i + k."""
    import torch

    params = params or {}
    channels, total = vocals.shape
    duration = total / sr
    mono = vocals.mean(axis=0)
    if spans is None:
        spans = speech_regions(_resample(mono, sr, 16000), 16000)
    spans = normalize_spans(spans, duration)
    out = vocals.copy()
    regions = plan_regions(spans, duration)
    tmp = tempfile.mkdtemp(prefix="sorant_voice_")
    fade = int(FADE * sr)
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1000000))
    try:
        if prepare_ref:
            from .reference import prepare

            prepared = os.path.join(tmp, "reference.wav")
            info = prepare(ref_path, prepared)
            if log is not None:
                log["reference"] = info
            ref_path = prepared
        ref_emb = None
        if takes > 1:
            from .speakers import _embed

            ref_emb = _embed(_resample(sf.read(ref_path, dtype="float32")[0], sf.info(ref_path).samplerate, 16000))
        for i, (rs, re_, inner) in enumerate(regions):
            a, b = int(rs * sr), int(re_ * sr)
            src_path = os.path.join(tmp, f"region_{i}.wav")
            sf.write(src_path, mono[a:b], sr, subtype="FLOAT")
            outs = []
            for k in range(max(1, takes)):
                torch.manual_seed(seed + 1000 * i + k)
                outs.append(engine.convert(src_path, ref_path, **params))
            if len(outs) > 1:
                from .takes import pick

                src16 = _resample(mono[a:b], sr, 16000)
                inner_frames = [(int((s - rs) * 50), int((e - rs) * 50)) for s, e in inner]
                best, scores = pick(src16, [_resample(w, wsr_, 16000) for w, wsr_ in outs], inner_frames, ref_emb)
                if log is not None:
                    log.setdefault("takes", []).append({"region": [round(rs, 2), round(re_, 2)], "picked": best, "scores": scores})
            else:
                best = 0
            wave, wsr = outs[best]
            if polish and polish != "off":
                from .enhance import enhance

                wave, wsr = enhance(wave, wsr, polish)
            wave = _fit(_resample(wave, wsr, sr), b - a)
            for s, e in inner:
                sa, sb = int(s * sr), int(e * sr)
                orig = mono[sa:sb]
                new = wave[sa - a : sb - a]
                o_rms = np.sqrt(np.mean(orig ** 2) + 1e-12)
                n_rms = np.sqrt(np.mean(new ** 2) + 1e-12)
                gain = np.clip(o_rms / n_rms, 10 ** (-12 / 20), 10 ** (12 / 20))
                new = new * gain
                ramp = np.ones(sb - sa, dtype=np.float32)
                f = min(fade, (sb - sa) // 2)
                if f > 0:
                    ramp[:f] = np.linspace(0, 1, f)
                    ramp[-f:] = np.linspace(1, 0, f)
                for c in range(channels):
                    out[c, sa:sb] = vocals[c, sa:sb] * (1 - ramp) + new * ramp
            if progress:
                progress(i + 1, len(regions))
    finally:
        for name in os.listdir(tmp):
            os.remove(os.path.join(tmp, name))
        os.rmdir(tmp)
    return out, spans
