"""
A long clip re-voiced in windows: reading one window of its picture, and
joining the windows' new sound back into one track.

For the re-voice that regenerates a clip's sound with a video model (MiniMax
H3), which makes about 13 s at a time, so a longer clip is cut into windows
that each run on their own. Two things here:

- **Reading a window.** Only that stretch is decoded: the file is seeked to the
  keyframe before it, and frames are picked by their timestamps at the rate
  asked for, scaled as they are converted. Loading a window by counting frames
  from the start decodes every frame before it too, which grows with how far
  into the clip the window is. A window that runs past the end of the clip is
  padded with its last frame and with silence, so it is always exactly as long
  as asked: the model only makes lengths on its own grid.
- **Joining windows.** Neighbouring windows overlap, and the seam between two
  is put where, inside the overlap, the two takes sound most alike and are
  quietest (a pause, usually), and crossfaded there. Cutting at a fixed time
  lands in the middle of words.
- **Loudness.** H3 makes its sound louder than what it was given: on a 122 s
  clip (2026-12-06) its windows came back 1.6–2.9 times as loud as the
  original and peaking at full scale. So each window is brought to the
  original's loudness where it replaces it before it goes in.
"""
import math

import numpy as np


def frame_size(width, height, megapixels, multiple):
    """The size a picture of width×height is scaled to: about `megapixels`,
    the aspect kept, each side a multiple of `multiple`."""
    scale = math.sqrt(megapixels * 1_000_000 / (width * height))
    w = max(multiple, int(round(width * scale / multiple)) * multiple)
    h = max(multiple, int(round(height * scale / multiple)) * multiple)
    return w, h


def read_window(path, start, frames, fps, megapixels, multiple):
    """`frames` RGB frames (uint8, frames×H×W×3) of the video at `path` from
    `start` seconds at `fps`, scaled to about `megapixels`. Each output frame is
    the last decoded one at or before its time; past the end, the last one.
    Only the frame on screen is held, so a 60 fps 4K source costs no more
    memory than the result."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        first = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        w, h = frame_size(stream.codec_context.width, stream.codec_context.height, megapixels, multiple)
        if start > 0:
            container.seek(int((first + start) / tb), stream=stream, backward=True, any_frame=False)
        out = np.empty((frames, h, w, 3), dtype=np.uint8)
        k = 0
        shown, shown_rgb = None, None

        def rgb(frame):
            return frame.to_ndarray(width=w, height=h, format="rgb24")

        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base) - first
            while k < frames and start + k / fps + 1e-4 < t:
                if shown is None:
                    # The clip starts after this output frame's time: show its first frame.
                    shown, shown_rgb = frame, rgb(frame)
                elif shown_rgb is None:
                    shown_rgb = rgb(shown)
                out[k] = shown_rgb
                k += 1
            if k >= frames:
                break
            shown, shown_rgb = frame, None
        if shown is None:
            raise RuntimeError(f"No frames could be read from {path} at {start:.2f} s.")
        if k < frames:
            out[k:] = shown_rgb if shown_rgb is not None else rgb(shown)
        return out


def window_sound(waveform, sample_rate, start, seconds):
    """[channels, samples] of `waveform` ([channels, samples]) from `start` for
    exactly `seconds`, padded with silence past the end."""
    a = int(round(start * sample_rate))
    n = int(round(seconds * sample_rate))
    piece = waveform[:, a:a + n]
    if piece.shape[1] < n:
        piece = np.concatenate([piece, np.zeros((waveform.shape[0], n - piece.shape[1]), dtype=waveform.dtype)], axis=1)
    return piece


def _rms(x, size, hop):
    """RMS of a mono signal in frames of `size` every `hop` samples."""
    if len(x) < size:
        return np.array([float(np.sqrt(np.mean(x ** 2)))]) if len(x) else np.zeros(1)
    count = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return np.sqrt(np.mean(x[idx] ** 2, axis=1))


def find_seam(a, b, sample_rate, margin):
    """Where, in samples from the start of two overlapping takes `a` and `b`
    (mono, the same length), to cut from one to the other: the point at least
    `margin` samples from either end where they differ least and are
    quietest. The middle when the overlap is too short to choose."""
    n = len(a)
    if n <= 2 * margin + 1:
        return n // 2
    size, hop = max(1, int(0.04 * sample_rate)), max(1, int(0.01 * sample_rate))
    diff = _rms(a - b, size, hop)
    loud = (_rms(a, size, hop) + _rms(b, size, hop)) / 2
    score = diff + 0.25 * loud
    # A little smoothing, so one quiet 40 ms inside a word does not win over a pause.
    if len(score) >= 5:
        score = np.convolve(score, np.ones(5) / 5, mode="same")
    centres = np.arange(len(score)) * hop + size // 2
    allowed = (centres >= margin) & (centres <= n - margin)
    if not allowed.any():
        return n // 2
    best = int(np.argmin(np.where(allowed, score, np.inf)))
    return int(centres[best])


# The most a window's loudness is moved: 12 dB either way.
MAX_GAIN = 10 ** (12 / 20)
# Below this RMS a stretch is silence, and there is no loudness to match.
SILENT = 1e-4


def loudness_gain(original, new, start, sample_rate, spans=None):
    """The gain that brings `new` ([channels, samples], starting at sample
    `start` of `original`) to the loudness of `original` where it replaces it:
    inside `spans` (seconds) when they cover half a second of it or more, else
    all of where the two overlap. 1 when either is silent there; at most
    MAX_GAIN either way."""
    total = original.shape[1]
    lo, hi = max(0, start), min(total, start + new.shape[1])
    if hi - lo < 2:
        return 1.0
    mask = np.zeros(hi - lo, dtype=bool)
    for a, b in spans or []:
        sa = max(int(round(float(a) * sample_rate)), lo)
        sb = min(int(round(float(b) * sample_rate)), hi)
        if sb > sa:
            mask[sa - lo:sb - lo] = True
    if mask.sum() < 0.5 * sample_rate:
        mask[:] = True
    ro = float(np.sqrt(np.mean(original[:, lo:hi][:, mask].astype(np.float64) ** 2)))
    rn = float(np.sqrt(np.mean(new[:, lo - start:hi - start][:, mask].astype(np.float64) ** 2)))
    if ro < SILENT or rn < SILENT:
        return 1.0
    return float(min(MAX_GAIN, max(1 / MAX_GAIN, ro / rn)))


def _ramp(n):
    """A raised-cosine rise over `n` samples, 0 → 1."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(np.float32)


def join_windows(windows, total, sample_rate, seam_fade):
    """One track of `total` samples from `windows`, a list of (start sample,
    [channels, samples]) in order of start. A window that overlaps the one
    before takes over at the seam `find_seam` picks, crossfaded; one that does
    not is laid in as it is. Returns (track, covered, seams): `covered` the
    [first, last) sample stretches some window reaches, and `seams` the sample
    each overlapping window takes over at."""
    channels = windows[0][1].shape[0]
    track = np.zeros((channels, total), dtype=np.float32)
    covered = []
    seams = []
    fade = max(2, int(seam_fade * sample_rate))
    for start, sound in windows:
        start = min(max(0, start), total)
        sound = sound[:, : total - start].astype(np.float32)
        end = start + sound.shape[1]
        if end <= start:
            continue
        reach = covered[-1][1] if covered else 0
        if not covered or start >= reach:
            track[:, start:end] = sound
            covered.append([start, end])
            continue
        overlap = min(reach, end) - start
        a = track[:, start:start + overlap].mean(axis=0)
        b = sound[:, :overlap].mean(axis=0)
        cut = start + find_seam(a, b, sample_rate, fade // 2 + 1)
        seams.append(cut)
        lo, hi = max(start, cut - fade // 2), min(start + overlap, cut + fade // 2)
        r = _ramp(hi - lo)
        track[:, lo:hi] = track[:, lo:hi] * (1 - r) + sound[:, lo - start:hi - start] * r
        track[:, hi:end] = sound[:, hi - start:]
        covered[-1][1] = max(reach, end)
    return track, [tuple(c) for c in covered], seams


def splice(original, new, sample_rate, spans, covered, fade):
    """`original` ([channels, samples]) with `new` (same shape) laid over it
    inside `spans` (seconds), each clipped to the `covered` stretches
    (samples), with fades of `fade` seconds at their edges. No spans: all of
    `covered`."""
    out = original.astype(np.float32).copy()
    total = out.shape[1]
    f = int(fade * sample_rate)
    if spans is None:
        pieces = [(lo, hi) for lo, hi in covered]
    else:
        pieces = []
        for a, b in spans:
            sa, sb = int(round(float(a) * sample_rate)), int(round(float(b) * sample_rate))
            for lo, hi in covered:
                pieces.append((max(sa, lo), min(sb, hi)))
    for sa, sb in pieces:
        sb = min(sb, total)
        if sb - sa < 2:
            continue
        ramp = np.ones(sb - sa, dtype=np.float32)
        k = min(f, (sb - sa) // 2)
        if k > 0:
            ramp[:k] = np.linspace(0, 1, k)
            ramp[-k:] = np.linspace(1, 0, k)
        out[:, sa:sb] = out[:, sa:sb] * (1 - ramp) + new[:, sa:sb] * ramp
    return np.clip(out, -1.0, 1.0)
