"""Deterministic exam planning/composition; generation backends supply verified WAVs.

This module does not synthesize speech, approve voices, or change speech speed.
Template gaps are distinct from model-generated internal prosody.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import wave
from pathlib import Path


ROLES = {"男", "女", "旁白"}


class InputError(ValueError):
    pass


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manuscript(text):
    """Explicit 部分/题号/提示/role syntax; reject ambiguous unlabeled lines."""
    sections = []
    section = question = None
    seen_sections = set()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        match = re.fullmatch(r"([^:：]+)[:：]\s*(.*)", line)
        if not match or not match[2].strip():
            raise InputError(f"第{lineno}行缺少明确标记或内容。请使用 部分、题号、提示、男、女、旁白 加冒号。")
        label, value = match[1].strip(), match[2].strip()
        if label == "部分":
            if value in seen_sections:
                raise InputError(f"第{lineno}行的部分标记重复：{value}")
            seen_sections.add(value)
            section = {"id": value, "prompt": None, "questions": []}
            sections.append(section)
            question = None
        elif section is None:
            raise InputError(f"第{lineno}行之前必须先声明部分。")
        elif label == "提示":
            if section["questions"] or section["prompt"] is not None:
                raise InputError(f"第{lineno}行的提示必须位于本部分题目之前，且仅声明一次。")
            section["prompt"] = value
        elif label == "题号":
            if any(q["id"] == value for q in section["questions"]):
                raise InputError(f"第{lineno}行的题号在当前部分重复：{value}")
            question = {"id": value, "turns": []}
            section["questions"].append(question)
        elif label in ROLES:
            if question is None:
                raise InputError(f"第{lineno}行之前必须先声明题号。")
            question["turns"].append({"role": label, "text": value})
        else:
            raise InputError(f"第{lineno}行出现未知标记：{label}")
    if not sections:
        raise InputError("文稿没有部分和题目。")
    for s in sections:
        if not s["questions"] or any(not q["turns"] for q in s["questions"]):
            raise InputError(f"部分{s['id']}存在空题目或没有题目。")
    return {"schema": "hh2-exam-manuscript-v1", "sections": sections}


def make_plan(manuscript, template, voices, model, controls=None):
    if set(voices) != ROLES or any(not isinstance(v, str) or not v for v in voices.values()):
        raise InputError("必须明确设置男、女、旁白三个角色的目标声线。")
    if not model.get("name") or not model.get("revision"):
        raise InputError("必须记录模型名称和固定版本。")
    controls = controls or {}
    segments, timeline = {}, []
    section_rules = template.get("sections", {})
    if set(section_rules) != {s["id"] for s in manuscript["sections"]}:
        raise InputError("模板与文稿的部分必须一一对应，不能缺失或多出。")
    order = template.get("section_order", [s["id"] for s in manuscript["sections"]])
    if not isinstance(order, list) or len(order) != len(section_rules) or set(order) != set(section_rules):
        raise InputError("模板部分顺序必须完整且不能重复。")
    by_id = {s["id"]: s for s in manuscript["sections"]}

    def add_segment(text, role, location):
        request = {"text": text, "voice": voices[role], "model": model,
                   "controls": controls.get(location, controls.get("default", {}))}
        key = canonical_hash(request)
        segments.setdefault(key, {"key": key, "request": request, "locations": []})
        if location not in segments[key]["locations"]:
            segments[key]["locations"].append(location)
        return key

    def add_gap(ms, reason):
        if ms:
            timeline.append({"type": "silence", "milliseconds": ms, "reason": reason})

    for s in (by_id[section_id] for section_id in order):
        rule = {"question_repeats": 1, "prompt_repeats": 1, "turn_gap_ms": 300,
                "repeat_gap_ms": 2000, "question_gap_ms": 5000, "prompt_gap_ms": 1000,
                **section_rules[s["id"]]}
        allowed = {"question_repeats", "prompt_repeats", "turn_gap_ms", "repeat_gap_ms",
                   "question_gap_ms", "prompt_gap_ms"}
        if set(rule) != allowed:
            raise InputError(f"部分{s['id']}的模板含未知设置。")
        for key, value in rule.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise InputError(f"{key}必须为整数。")
            low, high = (1, 5) if key.endswith("repeats") else (0, 600000)
            if not low <= value <= high:
                raise InputError(f"{key}超出允许范围{low}—{high}。")
        if s["prompt"]:
            location = f"{s['id']}/prompt"
            key = add_segment(s["prompt"], "旁白", location)
            for repeat in range(rule["prompt_repeats"]):
                timeline.append({"type": "audio", "key": key, "location": location,
                                 "play": repeat + 1, "kind": "prompt"})
                add_gap(rule["prompt_gap_ms"], "prompt_gap")
        for q in s["questions"]:
            turns = []
            for i, turn in enumerate(q["turns"]):
                location = f"{s['id']}/{q['id']}/{i + 1}"
                turns.append((add_segment(turn["text"], turn["role"], location), location))
            for repeat in range(rule["question_repeats"]):
                for i, (key, location) in enumerate(turns):
                    timeline.append({"type": "audio", "key": key, "location": location,
                                     "play": repeat + 1, "kind": "question"})
                    if i < len(turns) - 1:
                        add_gap(rule["turn_gap_ms"], "turn_gap")
                if repeat < rule["question_repeats"] - 1:
                    add_gap(rule["repeat_gap_ms"], "repeat_gap")
            add_gap(rule["question_gap_ms"], "question_gap")
    payload = {"schema": "hh2-exam-plan-v1", "manuscript": manuscript, "template": template,
               "voices": voices, "model": model, "controls": controls,
               "segments": list(segments.values()), "timeline": timeline,
               "format": {"sample_rate": 48000, "channels": 1, "sample_width_bytes": 2},
               "quality_approval": "pending"}
    payload["plan_sha256"] = canonical_hash(payload)
    return payload


def compose(plan, audio_index, output, *, max_seconds=7200):
    """Compose only when every requested segment has matching provenance and WAV format."""
    integrity = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if canonical_hash(integrity) != plan.get("plan_sha256"):
        raise InputError("组卷计划被修改，请重新生成计划。")
    fmt = plan["format"]
    checked = {}
    for segment in plan["segments"]:
        key = segment["key"]
        item = audio_index.get(key)
        if not item:
            raise InputError(f"缺少音频：{segment['locations']}。请先生成或导入对应片段。")
        if item.get("request") != segment["request"]:
            raise InputError("音频文本、声线、模型或参数与请求不一致，不能复用。")
        path = Path(item["path"])
        if not path.is_file() or file_hash(path) != item.get("sha256"):
            raise InputError(f"音频缺失或校验失败：{path.name}")
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (
                    fmt["sample_rate"], fmt["channels"], fmt["sample_width_bytes"], "NONE"):
                raise InputError(f"音频格式不统一：{path.name}，当前组卷要求48kHz单声道PCM16。")
            frames = w.getnframes()
            if frames <= 0:
                raise InputError(f"空音频：{path.name}")
            if len(w.readframes(frames)) != frames * fmt["channels"] * fmt["sample_width_bytes"]:
                raise InputError(f"音频数据截断：{path.name}")
        checked[key] = {**item, "frames": frames}
    timeline, cursor = [], 0
    for entry in plan["timeline"]:
        frames = checked[entry["key"]]["frames"] if entry["type"] == "audio" else round(
            entry["milliseconds"] * fmt["sample_rate"] / 1000)
        timeline.append({**entry, "start_frame": cursor, "frames": frames})
        cursor += frames
    if not math.isfinite(max_seconds) or max_seconds <= 0 or cursor > max_seconds * fmt["sample_rate"]:
        raise InputError("整卷超过设置的时长上限，请检查重复次数和间隔。")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    try:
        with wave.open(str(partial), "wb") as out:
            out.setparams((fmt["channels"], fmt["sample_width_bytes"], fmt["sample_rate"], 0, "NONE", "not compressed"))
            for entry in timeline:
                if entry["type"] == "audio":
                    with wave.open(checked[entry["key"]]["path"], "rb") as src:
                        for chunk in iter(lambda: src.readframes(65536), b""):
                            out.writeframesraw(chunk)
                else:
                    remaining = entry["frames"]
                    while remaining:
                        n = min(remaining, 65536)
                        out.writeframesraw(bytes(n * fmt["channels"] * fmt["sample_width_bytes"]))
                        remaining -= n
        os.replace(partial, output)
    finally:
        if partial.exists():
            partial.unlink()
    receipt = {"plan_sha256": plan["plan_sha256"], "output": str(output.resolve()),
               "sha256": file_hash(output), "frames": cursor, "sample_rate": fmt["sample_rate"],
               "duration_seconds": cursor / fmt["sample_rate"], "timeline": timeline,
               "audio_sources": checked, "quality_approval": "pending"}
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt
