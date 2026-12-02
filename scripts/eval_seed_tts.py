#!/usr/bin/env python3
"""
Seed-TTS-Eval aligned evaluation script.
Supports:
  - CER-Paraformer (zh): local paraformer-zh
  - WER-Whisper (en): local whisper-large-v3
  - SIM-WavLM: local wavlm_large_finetune.pth (Seed-TTS-Eval standard)
  - SIM-CAM++: optional local campplus.onnx (for historical comparison)
"""

import argparse
import json
import os
import string
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
SEED_TTS_EVAL_DIR = ROOT_DIR / "tools" / "seed-tts-eval"
UNISPEECH_SV_DIR = SEED_TTS_EVAL_DIR / "thirdparty" / "UniSpeech" / "downstreams" / "speaker_verification"

DEFAULT_PARAFORMER_DIR = ROOT_DIR / "model" / "evaluation-model" / "CER" / "paraformer-zh"
DEFAULT_WHISPER_DIR = ROOT_DIR / "model" / "evaluation-model" / "CER" / "whisper-large-v3"
DEFAULT_WAVLM_CKPT = ROOT_DIR / "model" / "evaluation-model" / "音色评测模型" / "wavlm_large_finetune" / "wavlm_large_finetune.pth"
DEFAULT_CAMPPLUS_ONNX = ROOT_DIR / "model" / "evaluation-model" / "音色评测模型" / "campplus.onnx"


def load_wav_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import scipy.signal
        wav = scipy.signal.resample(wav, int(len(wav) * 16000 / sr))
    return wav.astype(np.float32)


def compute_edit_distance_wer(hypo: str, truth: str, lang: str) -> dict:
    from jiwer import compute_measures
    from zhon.hanzi import punctuation

    punctuation_all = punctuation + string.punctuation
    for x in punctuation_all:
        if x == "'":
            continue
        truth = truth.replace(x, "")
        hypo = hypo.replace(x, "")

    truth = " ".join(truth.split())
    hypo = " ".join(hypo.split())

    if lang == "zh":
        truth_tok = " ".join(list(truth.replace(" ", "")))
        hypo_tok = " ".join(list(hypo.replace(" ", "")))
    elif lang == "en":
        truth_tok = truth.lower()
        hypo_tok = hypo.lower()
    else:
        raise ValueError(f"Unsupported lang: {lang}")

    measures = compute_measures(truth_tok, hypo_tok)
    ref_len = max(len(truth_tok.split(" ")), 1)
    return {
        "wer": float(measures["wer"]),
        "subs": float(measures["substitutions"]) / ref_len,
        "dele": float(measures["deletions"]) / ref_len,
        "inse": float(measures["insertions"]) / ref_len,
        "hypo": hypo,
        "truth": truth,
    }


def load_asr_model(lang: str, device: str, paraformer_dir: Path, whisper_dir: Path):
    if lang == "zh":
        from funasr import AutoModel
        return AutoModel(model=str(paraformer_dir), device=device, disable_update=True)
    elif lang == "en":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        processor = WhisperProcessor.from_pretrained(str(whisper_dir), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(str(whisper_dir), local_files_only=True).to(device)
        model.eval()
        return processor, model
    else:
        raise ValueError(f"Unsupported lang: {lang}")


def transcribe(asr_model, wav_path: str, lang: str, device: str) -> str:
    if lang == "zh":
        res = asr_model.generate(input=wav_path, batch_size_s=300)
        return res[0]["text"]
    else:
        processor, model = asr_model
        wav = load_wav_16k(wav_path)
        input_features = processor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        forced_decoder_ids = processor.get_decoder_prompt_ids(language="english", task="transcribe")
        with torch.inference_mode():
            predicted_ids = model.generate(input_features, forced_decoder_ids=forced_decoder_ids)
        return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]


def load_wavlm_sv(ckpt_path: Path, device: str):
    sys.path.insert(0, str(UNISPEECH_SV_DIR))
    from verification import init_model
    model = init_model("wavlm_large", str(ckpt_path))
    model = model.to(device).eval()
    return model


def wavlm_similarity(model, wav1_path: str, wav2_path: str, device: str) -> float:
    w1 = torch.from_numpy(load_wav_16k(wav1_path)).unsqueeze(0).to(device)
    w2 = torch.from_numpy(load_wav_16k(wav2_path)).unsqueeze(0).to(device)
    with torch.inference_mode():
        e1 = model(w1)
        e2 = model(w2)
        sim = F.cosine_similarity(e1, e2, dim=-1).item()
    return float(sim)


def main():
    parser = argparse.ArgumentParser(description="Seed-TTS-Eval aligned evaluation")
    parser.add_argument("--manifest", required=True, help="JSONL file with {audio, ref_audio, text, lang}")
    parser.add_argument("--output", required=True, help="Output JSONL/JSON summary path")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--paraformer_dir", type=Path, default=DEFAULT_PARAFORMER_DIR)
    parser.add_argument("--whisper_dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--wavlm_ckpt", type=Path, default=DEFAULT_WAVLM_CKPT)
    parser.add_argument("--skip_asr", action="store_true")
    parser.add_argument("--skip_sim", action="store_true")
    args = parser.parse_args()

    items = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    langs = sorted({item.get("lang", "zh") for item in items})

    asr_models = {}
    if not args.skip_asr:
        for lang in langs:
            asr_models[lang] = load_asr_model(lang, args.device, args.paraformer_dir, args.whisper_dir)

    wavlm_model = None
    if not args.skip_sim:
        wavlm_model = load_wavlm_sv(args.wavlm_ckpt, args.device)

    results = []
    for item in items:
        row = dict(item)
        lang = item.get("lang", "zh")
        if not args.skip_asr and item.get("text") and os.path.exists(item["audio"]):
            hypo = transcribe(asr_models[lang], item["audio"], lang, args.device)
            row["asr"] = compute_edit_distance_wer(hypo, item["text"], lang)
        if not args.skip_sim and item.get("ref_audio") and os.path.exists(item["audio"]) and os.path.exists(item["ref_audio"]):
            row["sim_wavlm"] = wavlm_similarity(wavlm_model, item["audio"], item["ref_audio"], args.device)
        results.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")

    wers = [r["asr"]["wer"] for r in results if "asr" in r]
    sims = [r["sim_wavlm"] for r in results if "sim_wavlm" in r]
    summary = {
        "count": len(results),
        "mean_wer_cer": float(np.mean(wers)) if wers else None,
        "mean_sim_wavlm": float(np.mean(sims)) if sims else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
