# Sorant voice — voice swap nodes for ComfyUI

Gives the speech in a soundtrack someone else's voice, copied from a short clip
of that voice, keeping the words and their timing (so lip sync on the picture
holds). Made for [Soran't](https://github.com/pwillia7/sorant)'s Voice swap and
Character swap, usable on its own.

| Node | What it does |
| --- | --- |
| Separate Voice (Sorant) | Voice and background, by BS-RoFormer (Viperx ep 317) |
| Find Speakers (Sorant) | Who talks when, as JSON: energy VAD, WeSpeaker's English CAM++, k-means with merged look-alikes, frame labels with pitch. No pyannote, no token. Given the clip (`video`), it also reads the faces: OpenCV YuNet + SFace, and LR-ASD for whose lips move with the voice, which names the voices and gives each speaker seen talking a face picture |
| Convert Voice (Sorant) | Gives chosen `[[start, end], …]` spans the reference's voice: Seed-VC v1 (the default), Seed-VC v2 or Vevo2. Each stretch is converted with 3 s of context; optional `polish` (off / light / repair) cleans up only the new voice; `trim_reference` (on) cuts the reference's pauses and keeps its best 20 s; `seed` makes a run repeatable; `takes` > 1 keeps the best of several versions |
| Clean Up Voice (Sorant) | Repairs a poor recording of the voice to copy: `light` (ClearerVoice MossFormer2 SE 48K, a denoising mask) or `repair` (that, then Sidon v0.1, which rebuilds it at 48 kHz) |
| Remix Voice (Sorant) | Lays the voice back over its background |
| Transcribe Voice (Sorant) | The words in a voice track with when each was said, as JSON (`{"language", "words": [[word, start, end], …]}`), by Whisper medium — the same file Vevo2 fetches |
| Window Words (Sorant) | A prompt for one window of time: a template with `{words}` and `{language}` filled from the words said in `[start, end)`, or a second template when nothing was. No model |
| Splice Sound (Sorant) | A new sound laid over the original inside `[[start, end], …]` spans with short fades; the new one starts at `offset` seconds, and outside it or the spans the original stays as it was. `match_loudness` first brings the new sound to the original's loudness inside the spans, within 12 dB; `keep_background` separates both (BS-RoFormer) and lays only the new voice over the original's own background, for a video model that redraws everything; with it, `polish` (`light` / `repair`) cleans up that voice inside the spans first, as Clean Up Voice does |
| Load Window (Sorant) | One window of a clip for a video model: its frames from `start` seconds at `fps`, scaled to about `megapixels` (sides a multiple of `multiple`), and the clip's sound for the same stretch. Seeks to the window rather than decoding everything before it, and is always exactly `frames` long: past the clip's end, the last frame and silence. No model |
| Join Windows (Sorant) | A clip re-voiced in overlapping windows, put back together: each window's saved sound (`[{"file": "audio/x.flac [output]", "start": seconds}, …]`), each seam put where the two takes in an overlap differ least and are quietest and crossfaded there, then laid over the original inside `spans` as Splice Sound does; `match_loudness` brings each window to the original's loudness first, and `keep_background` keeps only each window's voice, over the original's own background (BS-RoFormer), and `polish` (`light` / `repair`) cleans up that voice inside the spans first. Otherwise no model |
| Replace Sound (Sorant) | A video with its sound replaced. The picture is copied packet for packet, never decoded, so a clip of any length fits in memory (Get Video Components then Create Video holds every frame as float32: 25 MB a frame at 1080p). A picture MP4 cannot carry is re-encoded to H.264 one frame at a time. Encodes AAC, falling back to MP3 then Opus |

The last three are for re-voicing a clip with a video model instead of a voice
model: Soran't runs each ~13 s window of the clip through MiniMax H3 with the
picture frozen and the clip's own sound as the starting point, prompted with
that window's words, and splices the results back over the chosen lines.

To read a clip's sound, give ComfyUI's own Load Audio the video file: it reads
the audio stream alone.

Each node runs its models in a worker process (`worker.py`) with ComfyUI's own
Python: the vendored code's top-level packages (`modules`, `models`, `utils`)
stay out of ComfyUI's import space, and the VRAM is handed back when it ends.

## Install

Clone into `custom_nodes/`, then install the requirements with ComfyUI's Python,
constrained to what it already has so nothing it depends on moves:

```
python -s -m pip freeze > constraints.txt
python -s -m pip install -r custom_nodes/comfyui-sorant-voice/requirements.txt -c constraints.txt
```

Weights download on first use into `models/sorant_voice` (~8.7 GB for all three
engines and the separator).

## Licences

This pack is GPL-3.0, because it vendors Seed-VC (GPL-3.0). Vendored code and
its licences: `vendor/seed_vc` (Seed-VC, GPL-3.0, with descript-audio-codec's
VectorQuantize, MIT), `vendor/amphion` (Amphion, MIT), `vendor/roformer`
(python-audio-separator / BS-RoFormer, MIT), `vendor/clearvoice_se` (ClearerVoice-Studio, Apache-2.0, with rotary-embedding-torch 0.8.3, MIT), `vendor/sidon` (Sidon, MIT), `vendor/lr_asd` (LR-ASD code and its 3.4 MB `pretrain_AVA` weights, MIT, with python_speech_features 0.6, MIT). Patches for current
transformers/huggingface_hub are marked where made.

**Vevo2's weights are CC BY-NC-ND 4.0: non-commercial use only.** Seed-VC's and
the separator's weights follow their own model cards.
