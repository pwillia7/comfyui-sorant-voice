"""
Who speaks when, on a separated voice track, with nothing to download but the
CAM++ speaker model Seed-VC already uses — no pyannote, so no Hugging Face
account or token on the machine.

1. Speech: frame energy on the vocal stem, against its own loud frames. The
   background is gone, so energy is a fair voice-activity signal.
2. Windows of 1.5 s every 0.75 s across the speech, each embedded by CAM++.
3. Agglomerative clustering on cosine distance (average linkage), cut at a
   threshold, or at the number of speakers asked for.
4. Each 10 ms frame takes the vote of the windows covering it; runs shorter
   than 0.4 s are absorbed by their neighbours; same-speaker runs split by a gap
   under 0.5 s are joined.

The result is a starting point the person corrects on a timeline, not a
verdict: overlaps get one label, and two voices that sound alike may merge.
"""
import os

import numpy as np
import torch

from .engines import DEVICE, _vendor

FRAME = 0.01


def speech_regions(mono, sr, floor_db=-38.0, min_gap=0.35, min_len=0.25):
    hop = int(sr * FRAME)
    n = len(mono) // hop
    if n == 0:
        return []
    frames = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    loud = np.percentile(db, 95)
    active = db > max(loud + floor_db, -60.0)
    regions, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            regions.append([start * FRAME, i * FRAME])
            start = None
    if start is not None:
        regions.append([start * FRAME, n * FRAME])
    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if r[1] - r[0] >= min_len]


_campplus = None


def _speaker_model():
    global _campplus
    if _campplus is None:
        _vendor("seed_vc")
        from hf_utils import load_custom_model_from_hf
        from modules.campplus.DTDNN import CAMPPlus

        model = CAMPPlus(feat_dim=80, embedding_size=192)
        model.load_state_dict(torch.load(load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None), map_location="cpu"))
        _campplus = model.eval().to(DEVICE)
    return _campplus


@torch.no_grad()
def _embed(wave16):
    import torchaudio

    x = torch.tensor(wave16, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    feat = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    e = _speaker_model()(feat.unsqueeze(0))[0].float().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def _cluster(embs, expected, threshold):
    """K-means on the unit embeddings, k from the request or the best silhouette.

    Average linkage was the first version, and on a 70 s man-and-woman dialogue
    (2026-11-30) a few odd windows took the clusters it was asked for, leaving
    one speaker with nearly everything. K-means with k chosen by silhouette split
    the same windows 27/20 by voice. One speaker is kept when no split is clearly
    better than none (`threshold` is the silhouette a split has to beat, scaled).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(embs)
    if n < 3:
        return np.ones(n, dtype=int)
    fit = lambda k: KMeans(k, n_init=20, random_state=0).fit_predict(embs) + 1
    if expected and expected > 0:
        return fit(min(int(expected), n))
    best, best_score = np.ones(n, dtype=int), 0.12 * (threshold / 0.55)
    for k in range(2, min(6, n - 1) + 1):
        labels = fit(k)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embs, labels, metric="cosine")
        if score > best_score:
            best, best_score = labels, score
    return best


def find_speakers(mono16, expected=0, threshold=0.55):
    """mono16: float32 at 16 kHz. Returns {duration, segments:[{start,end,speaker}], speakers:[{id,seconds}]}."""
    from scipy.cluster.hierarchy import fcluster, linkage

    duration = len(mono16) / 16000
    regions = speech_regions(mono16, 16000)
    win, hop = 1.5, 0.75
    windows = []
    for s, e in regions:
        if e - s <= win:
            windows.append((s, e))
            continue
        t = s
        while t + win < e:
            windows.append((t, t + win))
            t += hop
        windows.append((max(s, e - win), e))
    if not windows:
        return {"duration": round(duration, 3), "segments": [], "speakers": []}

    embs = np.stack([_embed(mono16[int(s * 16000) : int(e * 16000)]) for s, e in windows])
    labels = _cluster(embs, expected, threshold)

    n = int(np.ceil(duration / FRAME))
    votes = {}
    for (s, e), lab in zip(windows, labels):
        a, b = int(s / FRAME), min(n, int(np.ceil(e / FRAME)))
        votes.setdefault(lab, np.zeros(n))[a:b] += 1
    speech = np.zeros(n, dtype=bool)
    for s, e in regions:
        speech[int(s / FRAME) : min(n, int(np.ceil(e / FRAME)))] = True
    keys = sorted(votes)
    stack = np.stack([votes[k] for k in keys])
    frame_label = np.where(speech & (stack.max(axis=0) > 0), np.array(keys)[stack.argmax(axis=0)], 0)

    runs = []
    for i, lab in enumerate(frame_label):
        if runs and runs[-1][2] == lab and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, lab])
    # Absorb short flips into the longer neighbour.
    changed = True
    while changed:
        changed = False
        for j, (a, b, lab) in enumerate(runs):
            if lab == 0 or (b - a) * FRAME >= 0.4:
                continue
            left = runs[j - 1] if j > 0 and runs[j - 1][2] != 0 else None
            right = runs[j + 1] if j + 1 < len(runs) and runs[j + 1][2] != 0 else None
            pick = max([r for r in (left, right) if r], key=lambda r: r[1] - r[0], default=None)
            if pick and pick[2] != lab:
                runs[j][2] = pick[2]
                changed = True
        merged = []
        for r in runs:
            if merged and merged[-1][2] == r[2] and merged[-1][1] == r[0]:
                merged[-1][1] = r[1]
            else:
                merged.append(list(r))
        runs = merged

    segments = []
    for a, b, lab in runs:
        if lab == 0:
            continue
        s, e = a * FRAME, b * FRAME
        if segments and segments[-1]["_lab"] == lab and s - segments[-1]["end"] < 0.5:
            segments[-1]["end"] = round(e, 2)
        else:
            segments.append({"start": round(s, 2), "end": round(e, 2), "_lab": lab})

    # Name speakers A, B, C… by how much they talk, most first.
    talk = {}
    for seg in segments:
        talk[seg["_lab"]] = talk.get(seg["_lab"], 0) + seg["end"] - seg["start"]
    order = sorted(talk, key=lambda k: -talk[k])
    names = {lab: chr(ord("A") + i) if i < 26 else f"S{i + 1}" for i, lab in enumerate(order)}
    for seg in segments:
        seg["speaker"] = names[seg.pop("_lab")]
    speakers = [{"id": names[lab], "seconds": round(talk[lab], 2)} for lab in order]
    return {"duration": round(duration, 3), "segments": segments, "speakers": speakers}
