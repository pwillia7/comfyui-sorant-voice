"""
The pack's worker: one task per process, run by nodes.py with ComfyUI's own
Python. Loading the models here instead of inside ComfyUI keeps the vendored
code's top-level packages (`modules`, `models`, `utils`) out of ComfyUI's import
space, and gives every byte of VRAM back when the task ends, so the video models
that run next have the card to themselves.

    python worker.py task.json

The task names its files; the worker writes its outputs to the paths given and
a result JSON to `result`. Progress goes to stdout as `SORANT_PROGRESS i n`.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main(task_path):
    task = json.load(open(task_path, "r", encoding="utf-8"))
    import numpy as np
    import soundfile as sf

    def progress(i, n):
        print(f"SORANT_PROGRESS {i} {n}", flush=True)

    def read(path):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data.T.copy(), sr

    result = {}
    t0 = time.time()
    kind = task["task"]
    if kind == "separate":
        from sorant_voice.separate import SR, separate
        from sorant_voice.spans import _resample

        # One sound, or several in `jobs` so the model loads once for all of them.
        jobs = task.get("jobs") or [{k: task[k] for k in ("input", "vocals", "background")}]
        for k, job in enumerate(jobs):
            mix, sr = read(job["input"])
            if mix.shape[0] == 1:
                mix = np.concatenate([mix, mix])
            mix = mix[:2]
            if sr != SR:
                mix = np.stack([_resample(c, sr, SR) for c in mix])
            vocals, background = separate(mix, lambda i, n, k=k: progress(k * n + i, len(jobs) * n))
            if job.get("polish", "off") != "off":
                from sorant_voice.enhance import polish_spans

                vocals = polish_spans(vocals, SR, job.get("spans"), job["polish"])
            sf.write(job["vocals"], vocals.T, SR, subtype="FLOAT")
            sf.write(job["background"], background.T, SR, subtype="FLOAT")
    elif kind == "speakers":
        from sorant_voice.speakers import find_speakers
        from sorant_voice.spans import _resample

        voc, sr = read(task["input"])
        mono16 = _resample(voc.mean(axis=0), sr, 16000)
        faces = None
        if task.get("video"):
            try:
                import cv2

                usable = hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")
            except ImportError:
                usable = False
            if usable:
                from sorant_voice.faces import who_is_speaking

                faces = who_is_speaking(task["video"], mono16, progress)
                print(f"faces: {faces['people']} people, {(faces['speaking'] >= 0).mean():.0%} of frames with someone seen speaking", flush=True)
            else:
                print("faces: skipped, this Python has no OpenCV 4.5.4 or later (opencv-python); finding speakers by voice alone", flush=True)
        result = find_speakers(mono16, expected=int(task.get("expected", 0)), threshold=float(task.get("threshold", 0.55)), faces=faces)
    elif kind == "convert":
        from sorant_voice.engines import engine
        from sorant_voice.spans import convert_spans

        voc, sr = read(task["input"])
        eng = engine(task["engine"])
        spans = task.get("spans")
        out, used = convert_spans(voc, sr, task["reference"], eng, spans=spans, params=task.get("params", {}), progress=progress, polish=task.get("polish", "off"),
            takes=int(task.get("takes", 1)), seed=task.get("seed"), prepare_ref=bool(task.get("trim_reference", True)),
        )
        sf.write(task["output"], out.T, sr, subtype="FLOAT")
        result = {"spans": used}
    elif kind == "enhance":
        from sorant_voice.enhance import enhance

        voc, sr = read(task["input"])
        out, osr = enhance(voc.mean(axis=0), sr, task["mode"])
        sf.write(task["output"], out, osr, subtype="FLOAT")
    elif kind == "transcribe":
        from sorant_voice.spans import _resample
        from sorant_voice.words import transcribe

        voc, sr = read(task["input"])
        result = transcribe(_resample(voc.mean(axis=0), sr, 16000), task.get("language", ""))
    elif kind == "soundtrack":
        from sorant_voice.soundtrack import replace_sound

        result = replace_sound(task["video"], task["input"], task["output"], task.get("audio_codec", "aac"), progress)
    else:
        raise ValueError(f"unknown task {kind!r}")
    result["seconds"] = round(time.time() - t0, 2)
    json.dump(result, open(task["result"], "w", encoding="utf-8"))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        traceback.print_exc()
        sys.exit(1)
