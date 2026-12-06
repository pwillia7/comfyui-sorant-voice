"""
Who speaks when, on a separated voice track, with no account or token on the
machine — no pyannote.

1. Speech: frame energy on the vocal stem, against its own loud frames. The
   background is gone, so energy is a fair voice-activity signal.
2. Who the speakers are: windows of 1.5 s every 0.75 s across the speech, each
   embedded by WeSpeaker's English CAM++, k-means with k by silhouette, and
   groups that sound alike merged (`_cluster`).
3. Where each one talks: every 10 ms frame scored by short windows against
   each speaker's mean voice, and by pitch where the speakers' pitches differ,
   then smoothed (`_label_frames`); short flips absorbed, near runs joined.

Tested on made-up two-person dialogues with quick turns (2026-11-30): 93% of
frames right for a woman and a man, 89% for two men. Still a starting point the
person corrects on a timeline: overlaps get one label, and shouting can split
one voice in two.

With the clip's picture (faces.py), step 2 starts from who is seen speaking:
a stretch where one face's lips clearly move with the voice is that person's,
and the rest of the speech goes to whoever's sampled voice it sounds most like,
or to a new speaker if it sounds like none of them (someone off screen). That
is what holds a voice together across scenes when it changes from one to the
next, as a video model's voices do: on a 122 s multi-scene H3 clip it found
83% of one speaker's speech where voices alone found 63% (2026-12-06).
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

# WeSpeaker's CAM++ trained on VoxCeleb (English), Apache-2.0, 66 MB. Seed-VC's
# own campplus_cn_common was the first choice; on a man-and-woman dialogue the
# English one put voices further apart (same-voice 0.45 against 0.22 across,
# where the Chinese one had 0.52 against 0.34). Same CAM++ network as the
# vendored class: only its last block is named `xvector.dense` and it carries
# the ArcMargin `projection`, which an embedding does not use.
SPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-campplus-LM"


def _speaker_model():
    global _campplus
    if _campplus is None:
        _vendor("seed_vc")
        from huggingface_hub import hf_hub_download
        from modules.campplus.DTDNN import CAMPPlus

        path = hf_hub_download(SPEAKER_REPO, "avg_model.pt", cache_dir=os.environ.get("SORANT_VOICE_HF"))
        state = torch.load(path, map_location="cpu")
        state = {k.replace("xvector.dense.", "dense."): v for k, v in state.items() if not k.startswith("projection.")}
        model = CAMPPlus(feat_dim=80, embedding_size=512)
        model.load_state_dict(state, strict=True)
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
    """K-means on the unit embeddings, then groups that sound alike merged.

    k is what was asked for, or the best silhouette from 2 to 6. Then any two
    groups whose mean voices are more alike than `threshold` (cosine) are one
    speaker: k-means always finds as many groups as it is given, and a single
    voice split in two still has halves 0.70–0.86 alike, where two people
    measured 0.04–0.37 (2026-11-30, three single voices, the Ramsay argument,
    a man-and-woman dialogue and three made-up two-person ones). Average
    linkage was the first version; a few odd windows took its clusters, and one
    speaker got nearly everything.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(embs)
    if n < 3:
        return np.ones(n, dtype=int)
    fit = lambda k: KMeans(k, n_init=20, random_state=0).fit_predict(embs) + 1
    if expected and expected > 0:
        return fit(min(int(expected), n))
    best, best_score = fit(2), -1.0
    for k in range(2, min(6, n - 1) + 1):
        labels = fit(k)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embs, labels, metric="cosine")
        if score > best_score:
            best, best_score = labels, score
    labels = best.copy()
    while True:
        keys = sorted(set(labels))
        if len(keys) < 2:
            break
        c = np.stack([embs[labels == k].mean(axis=0) for k in keys])
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
        sim = c @ c.T
        np.fill_diagonal(sim, -1)
        i, j = np.unravel_index(np.argmax(sim), sim.shape)
        if sim[i, j] <= threshold:
            break
        labels[labels == keys[j]] = keys[i]
    return labels


SHORT_WIN = 0.75
SHORT_HOP = 0.25
PITCH_APART = 3.0  # semitones between two speakers' medians before pitch is trusted


TOPK = 3  # with faces: a speaker is scored by their nearest samples, not their mean voice
NEAR = 0.35  # voice likeness (mean of the 3 nearest samples) to join someone seen speaking
ANCHOR = 0.6  # share of a 1.5 s window one face must speak for to name it
SEEN_BONUS = 0.5  # added to a frame's score for the face seen speaking it
FACE_BASE = 1
VOICE_BASE = 100


def _nearest(embs, labels, i, keys):
    return [float(np.sort(embs[labels == k] @ embs[i])[-TOPK:].mean()) for k in keys]


def _cluster_seen(embs, windows, speaking, expected, threshold):
    """Groups named by the faces seen speaking; None when no face spoke."""
    lab = np.zeros(len(embs), int)
    n = len(speaking)
    for i, (s, e) in enumerate(windows):
        v = speaking[int(s * 25):min(n, int(e * 25))]
        v = v[v >= 0]
        if len(v):
            counts = np.bincount(v)
            if counts.max() >= ANCHOR * (e - s) * 25:
                lab[i] = FACE_BASE + int(counts.argmax())
    seen = sorted(set(int(x) for x in lab if x))
    if not seen:
        return None
    for i in np.where(lab == 0)[0]:
        sims = _nearest(embs, lab, i, seen)
        if max(sims) >= NEAR:
            lab[i] = -seen[int(np.argmax(sims))]
    lab = np.abs(lab)
    left = np.where(lab == 0)[0]
    if len(left):
        lab[left] = VOICE_BASE + (_cluster(embs[left], 0, threshold) if len(left) >= 3 else np.ones(len(left), int))
    # A voice group of one or two windows is a stray, not a person: it joins its nearest.
    while True:
        keys = sorted(set(int(x) for x in lab))
        small = [k for k in keys if k >= VOICE_BASE and (lab == k).sum() < 3]
        target = expected if expected and expected > 0 else None
        if not small and not (target and len(keys) > target):
            break
        if len(keys) < 2:
            break
        k = small[0] if small else min(keys, key=lambda k: (lab == k).sum())
        others = [o for o in keys if o != k]
        rows = np.where(lab == k)[0]
        score = np.mean([_nearest(embs, lab, i, others) for i in rows], axis=0)
        lab[rows] = others[int(np.argmax(score))]
    return lab


def _label_frames(mono16, duration, regions, windows, embs, labels, speaking=None):
    """Each 10 ms frame of speech to a speaker.

    The 1.5 s windows decide who the speakers are; they are too long to say
    where one stops, since a quick reply puts both in one window. So every
    frame is scored by the short windows over it (0.75 s, every 0.25 s) against
    each speaker's mean voice, and, where two speakers' pitches sit at least
    three semitones apart, by how near its own pitch is to each of theirs —
    which settles a man answering a woman to the syllable. A 0.3 s median
    smooths what is left.
    """
    import librosa
    from scipy.ndimage import median_filter

    n = int(np.ceil(duration / FRAME))
    keys = sorted(set(int(l) for l in labels))
    centroids = np.stack([embs[labels == k].mean(axis=0) for k in keys])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
    speech = np.zeros(n, dtype=bool)
    for s, e in regions:
        speech[int(s / FRAME) : min(n, int(np.ceil(e / FRAME)))] = True
    if len(keys) == 1:
        return np.where(speech, keys[0], 0)

    score = np.zeros((len(keys), n))
    cover = np.zeros(n)
    for s, e in regions:
        t = s
        while True:
            u = min(e, t + SHORT_WIN)
            if u - t >= 0.3:
                e_ = _embed(mono16[int(t * 16000) : int(u * 16000)])
                if speaking is None:
                    sim = centroids @ e_
                else:
                    sim = np.array([np.sort(embs[labels == k] @ e_)[-TOPK:].mean() for k in keys])
                a, b = int(t / FRAME), min(n, int(np.ceil(u / FRAME)))
                score[:, a:b] += sim[:, None]
                cover[a:b] += 1
            if u >= e:
                break
            t += SHORT_HOP
    score /= np.maximum(cover, 1)
    # Frames no short window reached take their long window's say.
    for (s, e), lab in zip(windows, labels):
        a, b = int(s / FRAME), min(n, int(np.ceil(e / FRAME)))
        gap = cover[a:b] == 0
        score[keys.index(int(lab)), a:b][gap] += 1.0

    f0, voiced, _ = librosa.pyin(mono16, fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
    f0 = f0[:n] if len(f0) >= n else np.pad(f0, (0, n - len(f0)), constant_values=np.nan)
    voiced = (voiced[:n] if len(voiced) >= n else np.pad(voiced, (0, n - len(voiced)))) & speech
    semis = 12 * np.log2(np.where(voiced, f0, np.nan) / 100.0)
    first = np.argmax(score, axis=0)
    medians = np.array([np.nanmedian(semis[(first == i) & voiced]) if ((first == i) & voiced).any() else np.nan for i in range(len(keys))])
    if np.isfinite(medians).sum() >= 2:
        spread = np.nanmax(medians) - np.nanmin(medians)
        if spread >= PITCH_APART:
            near = -np.abs(semis[None, :] - medians[:, None]) / spread  # 0 at a speaker's own pitch
            near = np.nan_to_num(near, nan=0.0)
            score += 0.6 * np.where(voiced[None, :], near, 0.0)

    if speaking is not None:
        idx = np.minimum((np.arange(n) * FRAME * 25).astype(int), len(speaking) - 1)
        seen = speaking[idx]
        for j, k in enumerate(keys):
            if k < VOICE_BASE:
                score[j, seen == k - FACE_BASE] += SEEN_BONUS
    best = np.array(keys)[np.argmax(score, axis=0)]
    best = median_filter(best, size=31, mode="nearest")
    return np.where(speech, best, 0)


def find_speakers(mono16, expected=0, threshold=0.55, faces=None):
    """mono16: float32 at 16 kHz; faces: faces.who_is_speaking on the clip, or None.
    Returns {duration, segments:[{start,end,speaker}], speakers:[{id,seconds,face?}]},
    `face` a JPEG data URL of the person seen saying that speaker's lines."""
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
    speaking = faces["speaking"] if faces is not None and len(faces["speaking"]) else None
    labels = _cluster_seen(embs, windows, speaking, expected, threshold) if speaking is not None else None
    if labels is None:
        speaking = None
        labels = _cluster(embs, expected, threshold)

    frame_label = _label_frames(mono16, duration, regions, windows, embs, labels, speaking)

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
    if speaking is not None:
        from .faces import data_url

        for entry, lab in zip(speakers, order):
            jpeg = faces["thumbs"].get(int(lab) - FACE_BASE) if lab < VOICE_BASE else None
            if jpeg:
                entry["face"] = data_url(jpeg)
    return {"duration": round(duration, 3), "segments": segments, "speakers": speakers}
