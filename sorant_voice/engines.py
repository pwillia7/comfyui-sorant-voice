"""
The three voice-conversion engines, each loaded once per worker process.

Every engine takes a source wav path and a reference wav path and returns
(mono float32 numpy array, sample rate). All three keep the source's timing:
Seed-VC's streaming style conversion and Vevo2's AR stage would regenerate it,
and are not used. The vendored code lives under ../vendor; each engine puts its
own folder on sys.path, which is safe only because this runs in the worker
process, never inside ComfyUI (Seed-VC's top-level package is `modules`,
Amphion's are `models` and `utils`, and ComfyUI has a `utils` of its own).
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(os.path.dirname(HERE), "vendor")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _vendor(name):
    path = os.path.join(VENDOR, name)
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


def _load_mono(path, sr):
    import librosa

    return librosa.load(path, sr=sr)[0]


class SeedVC1:
    """Seed-VC v1, the speech model (whisper-small content, BigVGAN 22 kHz)."""

    sr = 22050
    hop = 256

    def __init__(self):
        _vendor("seed_vc")
        import yaml
        from hf_utils import load_custom_model_from_hf
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.campplus.DTDNN import CAMPPlus
        from modules.bigvgan import bigvgan
        from modules.audio import mel_spectrogram
        from transformers import AutoFeatureExtractor, WhisperModel

        ckpt, cfg_path = load_custom_model_from_hf(
            "Plachta/Seed-VC",
            "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
            "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
        )
        config = yaml.safe_load(open(cfg_path, "r"))
        params = recursive_munch(config["model_params"])
        params.dit_type = "DiT"
        model = build_model(params, stage="DiT")
        model, _, _, _ = load_checkpoint(model, None, ckpt, load_only_params=True, ignore_modules=[], is_distributed=False)
        for key in model:
            model[key].eval()
            model[key].to(DEVICE)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model = model

        campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus.load_state_dict(torch.load(load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None), map_location="cpu"))
        self.campplus = campplus.eval().to(DEVICE)

        vocoder = bigvgan.BigVGAN.from_pretrained(params.vocoder.name, use_cuda_kernel=False)
        vocoder.remove_weight_norm()
        self.vocoder = vocoder.eval().to(DEVICE)

        whisper_name = params.speech_tokenizer.name
        whisper = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16).to(DEVICE)
        del whisper.decoder
        self.whisper = whisper
        self.features = AutoFeatureExtractor.from_pretrained(whisper_name)

        spect = config["preprocess_params"]["spect_params"]
        args = dict(
            n_fft=spect["n_fft"], win_size=spect["win_length"], hop_size=spect["hop_length"],
            num_mels=spect["n_mels"], sampling_rate=self.sr, fmin=spect.get("fmin", 0),
            fmax=None if spect.get("fmax", "None") == "None" else 8000, center=False,
        )
        self.to_mel = lambda x: mel_spectrogram(x, **args)

    def _semantic(self, waves_16k):
        inputs = self.features([waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
        feats = self.whisper._mask_input_features(inputs.input_features, attention_mask=inputs.attention_mask).to(DEVICE)
        out = self.whisper.encoder(feats.to(self.whisper.encoder.dtype), head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True)
        return out.last_hidden_state.to(torch.float32)[:, : waves_16k.size(-1) // 320 + 1]

    def _semantic_long(self, waves_16k):
        if waves_16k.size(-1) <= 16000 * 30:
            return self._semantic(waves_16k)
        overlap = 5
        parts, buffer, done = [], None, 0
        while done < waves_16k.size(-1):
            if buffer is None:
                chunk = waves_16k[:, done : done + 16000 * 30]
            else:
                chunk = torch.cat([buffer, waves_16k[:, done : done + 16000 * (30 - overlap)]], dim=-1)
            feats = self._semantic(chunk)
            parts.append(feats if done == 0 else feats[:, 50 * overlap :])
            buffer = chunk[:, -16000 * overlap :]
            done += 30 * 16000 if done == 0 else chunk.size(-1) - 16000 * overlap
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def convert(self, src_path, ref_path, steps=30, likeness=0.7, **_):
        import torchaudio

        sr = self.sr
        src = torch.tensor(_load_mono(src_path, sr)).unsqueeze(0).float().to(DEVICE)
        ref = torch.tensor(_load_mono(ref_path, sr)[: sr * 25]).unsqueeze(0).float().to(DEVICE)
        src16 = torchaudio.functional.resample(src, sr, 16000)
        ref16 = torchaudio.functional.resample(ref, sr, 16000)
        s_alt = self._semantic_long(src16)
        s_ori = self._semantic(ref16)
        mel = self.to_mel(src)
        mel2 = self.to_mel(ref)
        feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        style2 = self.campplus((feat2 - feat2.mean(dim=0, keepdim=True)).unsqueeze(0))
        cond = self.model.length_regulator(s_alt, ylens=torch.LongTensor([mel.size(2)]).to(DEVICE), n_quantizers=3, f0=None)[0]
        prompt = self.model.length_regulator(s_ori, ylens=torch.LongTensor([mel2.size(2)]).to(DEVICE), n_quantizers=3, f0=None)[0]

        window = sr // self.hop * 30 - mel2.size(2)
        overlap_frames = 16
        overlap_wave = overlap_frames * self.hop
        chunks, previous, done = [], None, 0
        while done < cond.size(1):
            part = cond[:, done : done + window]
            last = done + window >= cond.size(1)
            cat = torch.cat([prompt, part], dim=1)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16):
                out = self.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(DEVICE), mel2, style2, None, steps, inference_cfg_rate=likeness)
                out = out[:, :, mel2.size(-1) :]
            wave = self.vocoder(out.float()).squeeze()[None]
            if done == 0 and last:
                chunks.append(wave[0].cpu().numpy())
                break
            if done == 0:
                chunks.append(wave[0, :-overlap_wave].cpu().numpy())
            else:
                body = wave[0].cpu().numpy() if last else wave[0, :-overlap_wave].cpu().numpy()
                chunks.append(_crossfade(previous, body, overlap_wave))
            if last:
                break
            previous = wave[0, -overlap_wave:].cpu().numpy()
            done += out.size(2) - overlap_frames
        return np.concatenate(chunks).astype(np.float32), sr


class SeedVC2:
    """Seed-VC v2 (ASTRAL content, CFM small). The AR model is never loaded: it is
    only for style conversion, which regenerates timing."""

    def __init__(self):
        path = _vendor("seed_vc")
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig
        from hf_utils import load_custom_model_from_hf
        from modules.v2 import vc_wrapper as vw

        cfg = DictConfig(yaml.safe_load(open(os.path.join(path, "configs", "v2", "vc_wrapper.yaml"), "r")))
        w = instantiate(cfg)
        strip = w.strip_prefix
        ckpt = torch.load(load_custom_model_from_hf(vw.DEFAULT_REPO_ID, vw.DEFAULT_CFM_CHECKPOINT), map_location="cpu")
        w.cfm.load_state_dict(strip(ckpt["net"]["cfm"], "module."), strict=False)
        w.cfm_length_regulator.load_state_dict(strip(ckpt["net"]["length_regulator"], "module."), strict=False)
        w.content_extractor_wide.load_state_dict(
            torch.load(load_custom_model_from_hf(vw.DEFAULT_CE_REPO_ID, vw.DEFAULT_CE_WIDE_CHECKPOINT), map_location="cpu"), strict=False
        )
        w.style_encoder.load_state_dict(
            torch.load(load_custom_model_from_hf(vw.DEFAULT_SE_REPO_ID, vw.DEFAULT_SE_CHECKPOINT, None), map_location="cpu"), strict=False
        )
        del w.ar
        self.w = w.to(DEVICE).eval()
        self.sr = w.sr

    @torch.no_grad()
    def convert(self, src_path, ref_path, steps=30, likeness=0.7, clarity=0.7, **_):
        import librosa

        w, sr = self.w, self.sr
        src = _load_mono(src_path, sr)
        ref = _load_mono(ref_path, sr)[: sr * (w.dit_max_context_len - 5)]
        src_t = torch.tensor(src).unsqueeze(0).float().to(DEVICE)
        ref_t = torch.tensor(ref).unsqueeze(0).float().to(DEVICE)
        src16 = torch.tensor(librosa.resample(src, orig_sr=sr, target_sr=16000)).unsqueeze(0).to(DEVICE)
        ref16 = torch.tensor(librosa.resample(ref, orig_sr=sr, target_sr=16000)).unsqueeze(0).to(DEVICE)
        src_mel = w.mel_fn(src_t)
        ref_mel = w.mel_fn(ref_t)
        ref_len = ref_mel.size(2)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16):
            src_idx = w._process_content_features(src16, is_narrow=False)
            ref_idx = w._process_content_features(ref16, is_narrow=False)
            style = w.compute_style(ref16)
            prompt, _ = w.cfm_length_regulator(ref_idx, ylens=torch.LongTensor([ref_len]).to(DEVICE))
            cond, _ = w.cfm_length_regulator(src_idx, ylens=torch.LongTensor([src_mel.size(2)]).to(DEVICE))

        window = sr // w.hop_size * w.dit_max_context_len - ref_len
        overlap_frames = w.overlap_frame_len
        overlap_wave = overlap_frames * w.hop_size
        chunks, previous, done = [], None, 0
        while done < cond.size(1):
            part = cond[:, done : done + window]
            last = done + window >= cond.size(1)
            cat = torch.cat([prompt, part], dim=1)
            n = cat.size(1)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float32):
                mel = w.cfm.inference(cat, torch.LongTensor([n]).to(DEVICE), ref_mel, style, steps, inference_cfg_rate=[clarity, likeness], random_voice=False)
            mel = mel[:, :, ref_len:n]
            wave = w.vocoder(mel).squeeze()[None]
            if done == 0 and last:
                chunks.append(wave[0].cpu().numpy())
                break
            if done == 0:
                chunks.append(wave[0, :-overlap_wave].cpu().numpy())
            else:
                body = wave[0].cpu().numpy() if last else wave[0, :-overlap_wave].cpu().numpy()
                chunks.append(_crossfade(previous, body, overlap_wave))
            if last:
                break
            previous = wave[0, -overlap_wave:].cpu().numpy()
            done += mel.size(2) - overlap_frames
        return np.concatenate(chunks).astype(np.float32), sr


class Vevo2:
    """Amphion Vevo2, flow-matching only (style-preserved VC). Weights are
    CC BY-NC-ND 4.0: non-commercial."""

    sr = 24000
    ALLOW = [
        "tokenizer/contentstyle_fvq16384_12.5hz/*",
        "acoustic_modeling/fm_emilia101k_singnet7k_repa/*",
        "vocoder/*",
    ]

    def __init__(self):
        _vendor("amphion")
        from huggingface_hub import snapshot_download
        import models.svc.vevo2.vevo2_utils as vu

        root = snapshot_download("RMSnow/Vevo2", allow_patterns=self.ALLOW, cache_dir=os.environ.get("SORANT_VOICE_HF"))
        fm = os.path.join(root, "acoustic_modeling", "fm_emilia101k_singnet7k_repa")
        stats = os.path.join(fm, "whisper_stats.pt")

        class Pipeline(vu.Vevo2InferencePipeline):
            def init_coco_tokenizer(self):
                # The checkpoint's config names the stats by a path inside the
                # Amphion repo; the same file ships beside the weights.
                self.fmt_cfg.model.coco.whisper_stats_path = stats
                super().init_coco_tokenizer()

        self.p = Pipeline(
            content_style_tokenizer_ckpt_path=os.path.join(root, "tokenizer", "contentstyle_fvq16384_12.5hz"),
            fmt_cfg_path=os.path.join(fm, "config.json"),
            fmt_ckpt_path=fm,
            vocoder_cfg_path=os.path.join(root, "vocoder", "config.json"),
            vocoder_ckpt_path=os.path.join(root, "vocoder"),
            device=DEVICE,
        )

    @torch.no_grad()
    def convert(self, src_path, ref_path, steps=32, match_pitch=True, **_):
        audio = self.p.inference_fm(
            src_wav_path=src_path,
            timbre_ref_wav_path=ref_path,
            use_pitch_shift=bool(match_pitch),
            flow_matching_steps=int(steps),
        )
        return audio.squeeze().float().cpu().numpy().astype(np.float32), self.sr


def _crossfade(a, b, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    b = b.copy()
    n = min(overlap, len(b))
    b[:n] = b[:n] * fade_in[:n] + a[-overlap:][:n] * fade_out[:n]
    return b


ENGINES = {"seedvc2": SeedVC2, "seedvc1": SeedVC1, "vevo2": Vevo2}
_loaded = {}


def engine(name):
    if name not in ENGINES:
        raise ValueError(f"Unknown voice engine {name!r}; expected one of {sorted(ENGINES)}")
    if name not in _loaded:
        _loaded[name] = ENGINES[name]()
    return _loaded[name]
