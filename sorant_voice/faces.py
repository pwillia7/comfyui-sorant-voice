"""
Who is speaking, seen in the picture: the faces in a clip, which of them is
moving its lips with the sound at each moment, and which faces are the same
person from one shot to the next.

1. Faces: OpenCV's YuNet on every other frame at 25 fps, 960 wide, so a face
   a few dozen pixels tall at the back of a wide shot is still found. Shots cut
   where the colour histogram jumps; faces are followed by overlap within one.
2. Lips: LR-ASD (vendor/lr_asd, MIT) scores each followed face, frame by frame,
   for whether its mouth moves with the voice track: the speaking face.
3. People: OpenCV's SFace embeds the faces, and tracks that look alike are one
   person, across shots.

Speakers.find_speakers takes what this finds: a confident speaking face names
the voice it hears, and every voice it named becomes samples of that person.

Tested 2026-12-06 on a 122 s multi-scene H3 clip: the person who said a
speaker's lines was found as one face across eleven scenes, and naming voices
by it took the finder from 63% to 83% of that speaker's speech.
"""
import base64
import os

import cv2
import numpy as np
import torch

from .engines import DEVICE, VENDOR

FPS = 25
DET_W = 960
DET_STEP = 2  # detect on every other frame; tracks fill the gaps
EMBED_EVERY = 3  # an identity sample every third detection
CUT = 0.45  # colour-histogram distance between frames that is a cut
LONGEST_SHOT = 30 * FPS
MIN_TRACK = 10  # frames
MIN_FACE = 14  # px at DET_W
SAME_PERSON = 0.36  # SFace cosine: OpenCV's own threshold for one identity
CROP_SCALE = 0.4
SPEAKING = 0.5  # LR-ASD score for "this face is talking"
MARGIN = 0.5  # and this far ahead of the next face

YUNET = ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
SFACE = ("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx")


def _hub(repo_file):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(*repo_file, cache_dir=os.environ.get("SORANT_VOICE_HF"))


def frames(path):
    """(index, BGR frame DET_W wide) at 25 fps, from the clip's own timestamps."""
    import av

    with av.open(path) as box:
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        half = 0.5 / float(stream.average_rate or 25)
        start = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        size = None
        k = 0
        for frame in box.decode(stream):
            if frame.time is None:
                continue
            if size is None:
                w, h = frame.width, frame.height
                size = (DET_W, int(round(h * DET_W / w / 2)) * 2) if w > DET_W else (w, h)
            # Each 25 fps slot takes the source frame nearest it.
            t = frame.time - start
            img = None
            while k / FPS < t + half:
                if img is None:
                    # Full size, then OpenCV's resize: twice as fast as swscale's.
                    img = frame.to_ndarray(format="bgr24")
                    if (img.shape[1], img.shape[0]) != size:
                        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
                yield k, img
                k += 1


def _hist(img):
    small = cv2.resize(img, (320, 180))
    h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _thumb(img, face):
    x, y, w, h = [float(v) for v in face[:4]]
    m = 0.35 * max(w, h)
    x0, y0 = int(max(0, x - m)), int(max(0, y - m))
    x1, y1 = int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    side = max(crop.shape[:2])
    pad = np.full((side, side, 3), 32, np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    pad[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(pad, (72, 72), interpolation=cv2.INTER_AREA)


def _tracks(dets, shots):
    from scipy.signal import medfilt

    tracks = []
    for a, b in shots:
        live = []
        for k in range(a, b):
            for item in dets.get(k, []):
                box = item["box"]
                near = [t for t in live if k - t["f"][-1] <= 10 and t["f"][-1] != k]
                best = max(near, key=lambda t: _iou(t["box"][-1], box), default=None)
                if best is not None and _iou(best["box"][-1], box) > 0.4:
                    t = best
                else:
                    t = {"f": [], "box": [], "emb": [], "thumbs": []}
                    live.append(t)
                t["f"].append(k)
                t["box"].append(box)
                if "emb" in item:
                    t["emb"].append(item["emb"])
                    if item["thumb"] is not None:
                        t["thumbs"].append((item["face"][2], item["thumb"]))
        for t in live:
            if t["f"][-1] - t["f"][0] + 1 < MIN_TRACK or not t["emb"]:
                continue
            if np.mean([bx[2] - bx[0] for bx in t["box"]]) < MIN_FACE:
                continue
            f = np.array(t["f"])
            bx = np.array(t["box"], dtype=np.float64)
            full = np.arange(f[0], f[-1] + 1)
            bx = np.stack([np.interp(full, f, bx[:, j]) for j in range(4)], 1)
            ks = min(13, len(full) - (1 - len(full) % 2))
            s = medfilt(np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) / 2, ks)
            cx = medfilt((bx[:, 0] + bx[:, 2]) / 2, ks)
            cy = medfilt((bx[:, 1] + bx[:, 3]) / 2, ks)
            e = np.mean(t["emb"], 0)
            thumb = max(t["thumbs"], key=lambda x: x[0])[1] if t["thumbs"] else None
            tracks.append({"full": full, "geo": (s, cx, cy), "emb": e / (np.linalg.norm(e) + 1e-9), "thumb": thumb, "len": len(full)})
    return tracks


def _crop(gray, geo, j):
    """The gray face-and-mouth crop LR-ASD reads (112 px): the authors' framing,
    padded with gray where it runs off the picture."""
    s, cx, cy = geo
    bs = s[j]
    y0, y1 = int(cy[j] - bs), int(cy[j] + bs * (1 + 2 * CROP_SCALE))
    x0, x1 = int(cx[j] - bs * (1 + CROP_SCALE)), int(cx[j] + bs * (1 + CROP_SCALE))
    if y1 <= y0 or x1 <= x0:
        return np.full((112, 112), 110, np.uint8)
    H, W = gray.shape
    face = np.full((y1 - y0, x1 - x0), 110, np.uint8)
    sy0, sy1, sx0, sx1 = max(0, y0), min(H, y1), max(0, x0), min(W, x1)
    if sy1 > sy0 and sx1 > sx0:
        face[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    return cv2.resize(face, (224, 224))[56:168, 56:168]


def _vendor_path():
    import sys

    if VENDOR not in sys.path:
        sys.path.insert(0, VENDOR)


class _LRASD(torch.nn.Module):
    def __init__(self):
        super().__init__()
        _vendor_path()
        from lr_asd.Model import ASD_Model

        self.model = ASD_Model()
        self.lossAV = torch.nn.Module()
        self.lossAV.FC = torch.nn.Linear(128, 2)


_asd = None


def _asd_model():
    global _asd
    if _asd is None:
        m = _LRASD()
        state = torch.load(os.path.join(VENDOR, "lr_asd", "pretrain_AVA.model"), map_location="cpu", weights_only=True)
        state = {k.replace("module.", ""): v for k, v in state.items() if not k.startswith("lossV.")}
        m.load_state_dict(state, strict=True)
        _asd = m.to(DEVICE).eval()
    return _asd


@torch.no_grad()
def _speaking_scores(track, voice16):
    """LR-ASD's score for each frame of one track (its own averaging over
    windows of 1–6 s, as the authors run it)."""
    m = _asd_model()
    from lr_asd.psf import mfcc

    audio = (np.clip(voice16, -1, 1) * 32767).astype(np.int16)
    a0 = int(track["full"][0] / FPS * 16000)
    a1 = int((track["full"][-1] + 1) / FPS * 16000)
    feats = mfcc(audio[a0:a1], 16000, numcep=13, winlen=0.025, winstep=0.010)
    video = track["crops"]
    length = min((feats.shape[0] - feats.shape[0] % 4) / 100, video.shape[0] / FPS)
    if length <= 0.2:
        return np.full(len(video), -9.0)
    feats = feats[:int(round(length * 100))]
    video = video[:int(round(length * FPS))]
    runs = []
    for dur in (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6):
        scores = []
        for i in range(int(np.ceil(length / dur))):
            a = feats[i * dur * 100:(i + 1) * dur * 100]
            v = video[i * dur * FPS:(i + 1) * dur * FPS]
            if len(a) < 4 or len(v) < 1:
                continue
            a = torch.tensor(a, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            v = torch.tensor(v, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            out = m.model.forward_audio_visual_backend(m.model.forward_audio_frontend(a), m.model.forward_visual_frontend(v))
            scores.extend(m.lossAV.FC(out.squeeze(1))[:, 1].float().cpu().numpy().ravel().tolist())
        runs.append(scores[:len(video)])
    n = min(len(r) for r in runs)
    out = np.full(len(track["full"]), -9.0)
    out[:n] = np.mean([r[:n] for r in runs], 0)
    return out


def _people(tracks):
    if len(tracks) < 2:
        return np.zeros(len(tracks), int)
    from sklearn.cluster import AgglomerativeClustering

    E = np.stack([t["emb"] for t in tracks])
    return AgglomerativeClustering(None, metric="cosine", linkage="average", distance_threshold=1 - SAME_PERSON).fit_predict(E)


def who_is_speaking(path, voice16, progress=None):
    """{n: frames at 25 fps, speaking: person per frame or -1, thumbs: {person: jpeg bytes}, people}.
    `voice16`: the separated voice, mono 16 kHz, for the lips to be matched to.

    One pass over the clip, a shot at a time: a shot's frames are kept (gray,
    DET_W wide) only until its faces are scored, and a shot longer than
    LONGEST_SHOT is cut there, so memory stays bounded on a long single take."""
    det = rec = None
    tracks = []
    shot = {"start": 0, "gray": {}, "dets": {}}
    prev = None
    n = 0
    total = max(1, int(len(voice16) / 16000 * FPS))

    def close(end):
        for t in _tracks(shot["dets"], [(shot["start"], end)]):
            t["crops"] = np.stack([_crop(shot["gray"][int(k)], t["geo"], j) for j, k in enumerate(t["full"])])
            t["scores"] = _speaking_scores(t, voice16)
            del t["crops"]
            tracks.append(t)
        shot["gray"].clear()
        shot["dets"].clear()

    for k, img in frames(path):
        if det is None:
            det = cv2.FaceDetectorYN.create(_hub(YUNET), "", (img.shape[1], img.shape[0]), 0.6)
            rec = cv2.FaceRecognizerSF.create(_hub(SFACE), "")
        h = _hist(img)
        if prev is not None and (cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > CUT or k - shot["start"] >= LONGEST_SHOT):
            close(k)
            shot["start"] = k
        prev = h
        n = k + 1
        shot["gray"][k] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if k % DET_STEP == 0:
            _, found = det.detect(img)
            faces = []
            for f in [] if found is None else found:
                item = {"face": f, "box": [f[0], f[1], f[0] + f[2], f[1] + f[3]]}
                if (k // DET_STEP) % EMBED_EVERY == 0 and f[2] >= MIN_FACE:
                    e = rec.feature(rec.alignCrop(img, f))[0]
                    item["emb"] = e / (np.linalg.norm(e) + 1e-9)
                    item["thumb"] = _thumb(img, f)
                faces.append(item)
            shot["dets"][k] = faces
        if progress and k % 50 == 0:
            progress(min(k, total - 1), total)
    close(n)

    speaking = np.full(n, -1, int)
    if not tracks:
        return {"n": n, "speaking": speaking, "thumbs": {}, "people": 0}
    people = _people(tracks)
    best = np.full(n, -9.0)
    second = np.full(n, -9.0)
    who = np.full(n, -1, int)
    for t, p in zip(tracks, people):
        idx, sc = t["full"], t["scores"]
        keep = idx < n
        idx, sc = idx[keep], sc[keep]
        higher = sc > best[idx]
        second[idx] = np.where(higher, best[idx], np.maximum(second[idx], sc))
        who[idx] = np.where(higher, p, who[idx])
        best[idx] = np.where(higher, sc, best[idx])
    speaking = np.where((best > SPEAKING) & (best - second > MARGIN), who, -1)
    thumbs = {}
    for p in sorted(set(int(x) for x in people)):
        mine = [t for t, q in zip(tracks, people) if q == p and t["thumb"] is not None]
        if mine:
            ok, jpg = cv2.imencode(".jpg", max(mine, key=lambda t: t["len"])["thumb"], [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                thumbs[p] = jpg.tobytes()
    return {"n": n, "speaking": speaking, "thumbs": thumbs, "people": len(set(int(x) for x in people))}


def data_url(jpeg):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
