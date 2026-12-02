"""
The words in a voice track, with when each was said, and the stretch of them a
window of time holds.

For the re-voice that regenerates a clip's sound with a video model (MiniMax
H3) rather than converting it: H3 is told the words it is to say, and without
them it says nothing intelligible — tested 2026-12-01, a prompt with no words
came back 93–100% wrong at the same strength that kept every word with them.
"""
import json
import os

MODEL = "medium"  # multilingual; the pack already fetches it for Vevo2


def transcribe(mono16, language=""):
    """mono16: float32 at 16 kHz. Returns {"language": "English", "words": [[word, start, end], …]}."""
    import numpy as np
    import torch
    import whisper
    from whisper.tokenizer import LANGUAGES

    model = whisper.load_model(MODEL, device="cuda" if torch.cuda.is_available() else "cpu", download_root=os.environ.get("SORANT_VOICE_WHISPER"))
    out = model.transcribe(
        np.ascontiguousarray(mono16, dtype=np.float32),
        language=language or None,
        temperature=0,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    words = [
        [w["word"].strip(), round(float(w["start"]), 3), round(float(w["end"]), 3)]
        for seg in out.get("segments", [])
        for w in seg.get("words", [])
        if w["word"].strip()
    ]
    code = out.get("language") or language or "en"
    return {"language": LANGUAGES.get(code, code).title(), "words": words}


def window_lines(transcript, start, end, spans=None):
    """The words said in [start, end), in order, grouped into lines by whether
    each falls in one of `spans` (a word's middle decides). Returns
    ([(chosen, text), …], language). No spans: every word is chosen."""
    data = json.loads(transcript) if isinstance(transcript, str) else transcript
    lines = []
    for w, s, e in data.get("words", []):
        mid = (s + e) / 2
        if not start <= mid < end:
            continue
        chosen = spans is None or any(a <= mid < b for a, b in spans)
        if lines and lines[-1][0] == chosen:
            lines[-1][1].append(w)
        else:
            lines.append((chosen, [w]))
    return [(c, " ".join(ws)) for c, ws in lines], data.get("language", "English")
