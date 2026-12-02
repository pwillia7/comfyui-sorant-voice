"""
ComfyUI nodes for voice swap: separate a voice from its background, find who
speaks when, give chosen stretches a new voice, and mix it back.

Each node hands its work to worker.py in a separate process (see there for
why), after asking ComfyUI to unload its own models so the worker has the card.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import uuid

import numpy as np
import soundfile as sf
import torch

import comfy.model_management as mm
import folder_paths

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "worker.py")
MODELS = os.path.join(folder_paths.models_dir, "sorant_voice")

ENGINES = ["seedvc1", "seedvc2", "vevo2"]


def _env():
    env = dict(os.environ)
    hf = os.path.join(MODELS, "hf")
    env.update(
        SORANT_VOICE_HF=hf,
        HF_HUB_CACHE=hf,
        SORANT_VOICE_WHISPER=os.path.join(MODELS, "whisper"),
        PYTHONIOENCODING="utf-8",
    )
    # The worker never needs ComfyUI's own paths, and some of them clash.
    env.pop("PYTHONPATH", None)
    return env


def _run(task, label, unload=True):
    os.makedirs(MODELS, exist_ok=True)
    if unload:
        mm.unload_all_models()
        mm.soft_empty_cache()
    tmp = tempfile.mkdtemp(prefix="sorant_voice_")
    task = dict(task, result=os.path.join(tmp, "result.json"))
    task_path = os.path.join(tmp, "task.json")
    with open(task_path, "w", encoding="utf-8") as f:
        json.dump(task, f)
    proc = subprocess.Popen(
        [sys.executable, "-s", WORKER, task_path],
        cwd=HERE, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    tail = []

    def pump():
        for line in proc.stdout:
            line = line.rstrip()
            tail.append(line)
            del tail[:-40]
            if not line.startswith("SORANT_PROGRESS"):
                print(f"[Sorant voice] {line}")

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    while proc.poll() is None:
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
        if mm.processing_interrupted():
            proc.kill()
            proc.wait()
            raise mm.InterruptProcessingException()
    reader.join(timeout=5)
    if proc.returncode != 0:
        detail = "\n".join(tail[-15:])
        raise RuntimeError(f"Voice {label} failed in its worker:\n{detail}")
    with open(task["result"], "r", encoding="utf-8") as f:
        return json.load(f), tmp


def _write(audio, path):
    wave = audio["waveform"][0].float().cpu().numpy()  # [C, T]
    sf.write(path, wave.T, int(audio["sample_rate"]), subtype="FLOAT")


def _read(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(data.T.copy()).unsqueeze(0), "sample_rate": sr}


def _cleanup(tmp):
    for name in os.listdir(tmp):
        try:
            os.remove(os.path.join(tmp, name))
        except OSError:
            pass
    try:
        os.rmdir(tmp)
    except OSError:
        pass


class SorantVoiceSeparate:
    """Splits a soundtrack into the voice and everything else (BS-RoFormer)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("voice", "background")
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, audio):
        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            src = os.path.join(tmp, "mix.wav")
            _write(audio, src)
            _, work = _run({"task": "separate", "input": src, "vocals": os.path.join(tmp, "v.wav"), "background": os.path.join(tmp, "b.wav")}, "separation")
            _cleanup(work)
            return (_read(os.path.join(tmp, "v.wav")), _read(os.path.join(tmp, "b.wav")))
        finally:
            _cleanup(tmp)


class SorantVoiceFindSpeakers:
    """Who speaks when, as JSON: {duration, segments:[{start,end,speaker}], speakers:[{id,seconds}]}.
    Reads the separated voice. An output node, so the JSON lands in the run's history."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voice": ("AUDIO",),
                "expected_speakers": ("INT", {"default": 0, "min": 0, "max": 12, "tooltip": "0 finds the number itself."}),
                "threshold": ("FLOAT", {"default": 0.55, "min": 0.2, "max": 0.9, "step": 0.01, "tooltip": "Two groups of speech more alike than this are one speaker. Higher splits voices more readily."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("speakers",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Sorant/voice"

    def run(self, voice, expected_speakers, threshold):
        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            src = os.path.join(tmp, "voice.wav")
            _write(voice, src)
            result, work = _run({"task": "speakers", "input": src, "expected": expected_speakers, "threshold": threshold}, "speaker search")
            _cleanup(work)
        finally:
            _cleanup(tmp)
        result.pop("seconds", None)
        text = json.dumps(result)
        return {"ui": {"text": [text]}, "result": (text,)}


class SorantVoiceConvert:
    """Gives the chosen stretches of a voice track a new voice, copied from a
    reference clip. Outside the spans the original voice is kept."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voice": ("AUDIO",),
                "reference": ("AUDIO",),
                "engine": (ENGINES, {"default": "seedvc1"}),
                "spans": ("STRING", {"default": "", "multiline": True, "tooltip": "JSON [[start, end], …] in seconds. Empty: every stretch of speech."}),
                "steps": ("INT", {"default": 30, "min": 4, "max": 100}),
                "likeness": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Seed-VC: how hard it pulls toward the reference voice."}),
                "clarity": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Seed-VC v2: how hard it holds the words."}),
                "match_pitch": ("BOOLEAN", {"default": True, "tooltip": "Vevo2: shift the source toward the reference's pitch first."}),
            },
            "optional": {
                "polish": (["off", "light", "repair"], {"default": "off", "tooltip": "Clean up the converted voice before it goes back in: repair rebuilds it at 48 kHz (Sidon), which takes out the models' roughness."}),
                "takes": ("INT", {"default": 1, "min": 1, "max": 5, "tooltip": "Make this many versions of each stretch and keep the one that best keeps the words and sounds most like the reference. Each extra take costs another conversion."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "The same seed and inputs give the same result."}),
                "trim_reference": ("BOOLEAN", {"default": True, "tooltip": "Cut the pauses out of the reference, and keep its 20 s that sound most like the whole clip."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("voice",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, voice, reference, engine, spans, steps, likeness, clarity, match_pitch, polish="off", takes=1, seed=0, trim_reference=True):
        parsed = None
        if spans.strip():
            try:
                parsed = [[float(s), float(e)] for s, e in json.loads(spans)]
            except Exception as exc:
                raise ValueError(f"spans must be JSON like [[1.5, 4.0]]: {exc}")
            if not parsed:
                return (voice,)
        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            src = os.path.join(tmp, "voice.wav")
            ref = os.path.join(tmp, "reference.wav")
            out = os.path.join(tmp, "out.wav")
            _write(voice, src)
            r = reference["waveform"][0].float().mean(dim=0, keepdim=True)
            _write({"waveform": r.unsqueeze(0), "sample_rate": reference["sample_rate"]}, ref)
            params = {"steps": steps, "likeness": likeness, "clarity": clarity, "match_pitch": match_pitch}
            _, work = _run({"task": "convert", "engine": engine, "input": src, "reference": ref, "output": out, "spans": parsed, "params": params, "polish": polish, "takes": takes, "seed": seed, "trim_reference": trim_reference}, "conversion")
            _cleanup(work)
            return (_read(out),)
        finally:
            _cleanup(tmp)


class SorantVoiceCleanUp:
    """Repairs a poor recording of a voice — a phone mic, a voice message —
    before it is copied. "light": ClearerVoice's MossFormer2 denoiser, which
    only filters. "repair": that, then Sidon, which rebuilds the voice at
    48 kHz. "off" passes it through. Returns 48 kHz mono."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"voice": ("AUDIO",), "mode": (["light", "repair", "off"], {"default": "light"})}}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("voice",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, voice, mode):
        if mode == "off":
            return (voice,)
        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            src = os.path.join(tmp, "voice.wav")
            out = os.path.join(tmp, "clean.wav")
            _write(voice, src)
            _, work = _run({"task": "enhance", "input": src, "output": out, "mode": mode}, "clean-up")
            _cleanup(work)
            return (_read(out),)
        finally:
            _cleanup(tmp)


class SorantVoiceRemix:
    """Lays a voice back over its background. Lengths follow the background."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voice": ("AUDIO",),
                "background": ("AUDIO",),
                "voice_gain_db": ("FLOAT", {"default": 0.0, "min": -24.0, "max": 24.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, voice, background, voice_gain_db):
        import torchaudio

        bg = background["waveform"].float()
        v = voice["waveform"].float()
        sr = int(background["sample_rate"])
        if int(voice["sample_rate"]) != sr:
            v = torchaudio.functional.resample(v, int(voice["sample_rate"]), sr)
        if v.shape[1] != bg.shape[1]:
            v = v.mean(dim=1, keepdim=True).expand(-1, bg.shape[1], -1)
        n = bg.shape[-1]
        v = v[..., :n] if v.shape[-1] >= n else torch.nn.functional.pad(v, (0, n - v.shape[-1]))
        mix = bg + v * (10 ** (voice_gain_db / 20))
        peak = mix.abs().max()
        if peak > 0.99:
            mix = mix * (0.99 / peak)
        return ({"waveform": mix, "sample_rate": sr},)


class SorantVoiceSoundtrack:
    """A video with its sound replaced. The picture's packets are copied as they
    are, never decoded, so a clip of any length fits in memory — Get Video
    Components then Create Video holds every frame as float32 (25 MB a frame at
    1080p). Runs in the worker, so an FFmpeg abort fails the node, not ComfyUI;
    AAC is tried first, then MP3, then Opus."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "audio": ("AUDIO",)}}

    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, video, audio):
        from comfy_api.latest import InputImpl

        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            # A file as it was loaded is copied here as it is, without a decode;
            # anything else (trimmed, cropped, made from frames) is written out first.
            source = os.path.join(tmp, "source.mp4")
            video.save_to(source)
            sound = os.path.join(tmp, "sound.wav")
            _write(audio, sound)
            out_dir = os.path.join(folder_paths.get_temp_directory(), "sorant_voice")
            os.makedirs(out_dir, exist_ok=True)
            output = os.path.join(out_dir, f"soundtrack_{uuid.uuid4().hex}.mp4")
            errors = []
            for codec in ("aac", "libmp3lame", "libopus"):
                try:
                    _, work = _run({"task": "soundtrack", "video": source, "input": sound, "output": output, "audio_codec": codec}, "soundtrack", unload=False)
                    _cleanup(work)
                    return (InputImpl.VideoFromFile(output),)
                except RuntimeError as exc:
                    errors.append(f"{codec}: {exc}")
                    print(f"[Sorant voice] the soundtrack failed with {codec}, trying the next encoder")
            raise RuntimeError("Could not put the new sound on the video:\n" + "\n".join(errors))
        finally:
            _cleanup(tmp)


class SorantVoiceTranscribe:
    """The words in a voice track with when each was said, as JSON, for Window
    Words. Whisper medium, run once over the whole track."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voice": ("AUDIO",),
                "language": ("STRING", {"default": "", "tooltip": "A Whisper language code such as en; empty finds it itself."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("transcript",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, voice, language):
        tmp = tempfile.mkdtemp(prefix="sorant_voice_in_")
        try:
            src = os.path.join(tmp, "voice.wav")
            _write(voice, src)
            result, work = _run({"task": "transcribe", "input": src, "language": language.strip()}, "transcription")
            _cleanup(work)
        finally:
            _cleanup(tmp)
        result.pop("seconds", None)
        return (json.dumps(result),)


class SorantVoiceWindowWords:
    """A prompt for one window of time, from the words said in [start, end).

    Each run of words in one of `spans` becomes a `chosen_line`, each run
    outside them an `other_line`, in the order they were said, and the lines
    go into `template` at {lines}; {words} and {language} are filled in each
    line. With no spans every word is chosen. With no words at all the prompt
    is `silent_template`. No model; runs in ComfyUI itself."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {"forceInput": True}),
                "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.001}),
                "end": ("FLOAT", {"default": 15.0, "min": 0.0, "max": 100000.0, "step": 0.001}),
                "spans": ("STRING", {"default": "", "multiline": True, "tooltip": "JSON [[start, end], …]: whose words are the chosen lines. Empty: all of them."}),
                "template": ("STRING", {"multiline": True, "default": "{lines}"}),
                "chosen_line": ("STRING", {"multiline": True, "default": "(S1) says: <d>[{language}] {words}</d>"}),
                "other_line": ("STRING", {"multiline": True, "default": "(S2) says: <d>[{language}] {words}</d>"}),
                "silent_template": ("STRING", {"multiline": True, "default": "No one speaks."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, transcript, start, end, spans, template, chosen_line, other_line, silent_template):
        from .sorant_voice.words import window_lines

        parsed = json.loads(spans) if spans.strip() else None
        lines, language = window_lines(transcript, start, end, parsed)
        if not lines:
            return (silent_template,)
        text = " ".join((chosen_line if chosen else other_line).replace("{words}", words).replace("{language}", language) for chosen, words in lines)
        return (template.replace("{lines}", text),)


class SorantVoiceSplice:
    """`original` with `new` laid over it inside `spans`, with short fades.
    `new` starts at `offset` seconds into `original`; anything outside it, or
    outside the spans, stays as it was. Empty spans: all of `new`."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original": ("AUDIO",),
                "new": ("AUDIO",),
                "offset": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.001}),
                "spans": ("STRING", {"default": "", "multiline": True, "tooltip": "JSON [[start, end], …] in seconds of `original`. Empty: everywhere `new` covers."}),
                "fade": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 1.0, "step": 0.005}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "run"
    CATEGORY = "Sorant/voice"

    def run(self, original, new, offset, spans, fade):
        import torchaudio

        out = original["waveform"].float().clone()
        sr = int(original["sample_rate"])
        n = new["waveform"].float()
        if int(new["sample_rate"]) != sr:
            n = torchaudio.functional.resample(n, int(new["sample_rate"]), sr)
        if n.shape[1] != out.shape[1]:
            n = n.mean(dim=1, keepdim=True).expand(-1, out.shape[1], -1)
        total, start = out.shape[-1], int(round(offset * sr))
        covered = (offset, offset + n.shape[-1] / sr)
        parsed = json.loads(spans) if spans.strip() else [list(covered)]
        f = int(fade * sr)
        for a, b in parsed:
            a, b = max(float(a), covered[0]), min(float(b), covered[1], total / sr)
            sa, sb = int(round(a * sr)), int(round(b * sr))
            if sb - sa < 2:
                continue
            ramp = torch.ones(sb - sa)
            k = min(f, (sb - sa) // 2)
            if k > 0:
                ramp[:k] = torch.linspace(0, 1, k)
                ramp[-k:] = torch.linspace(1, 0, k)
            piece = n[..., sa - start:sb - start]
            out[..., sa:sb] = out[..., sa:sb] * (1 - ramp) + piece * ramp
        return ({"waveform": out, "sample_rate": sr},)


NODE_CLASS_MAPPINGS = {
    "SorantVoiceSeparate": SorantVoiceSeparate,
    "SorantVoiceFindSpeakers": SorantVoiceFindSpeakers,
    "SorantVoiceConvert": SorantVoiceConvert,
    "SorantVoiceCleanUp": SorantVoiceCleanUp,
    "SorantVoiceRemix": SorantVoiceRemix,
    "SorantVoiceSoundtrack": SorantVoiceSoundtrack,
    "SorantVoiceTranscribe": SorantVoiceTranscribe,
    "SorantVoiceWindowWords": SorantVoiceWindowWords,
    "SorantVoiceSplice": SorantVoiceSplice,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SorantVoiceSeparate": "Separate Voice (Sorant)",
    "SorantVoiceFindSpeakers": "Find Speakers (Sorant)",
    "SorantVoiceConvert": "Convert Voice (Sorant)",
    "SorantVoiceCleanUp": "Clean Up Voice (Sorant)",
    "SorantVoiceRemix": "Remix Voice (Sorant)",
    "SorantVoiceSoundtrack": "Replace Sound (Sorant)",
    "SorantVoiceTranscribe": "Transcribe Voice (Sorant)",
    "SorantVoiceWindowWords": "Window Words (Sorant)",
    "SorantVoiceSplice": "Splice Sound (Sorant)",
}
