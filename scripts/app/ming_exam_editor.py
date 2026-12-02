"""Local Ming exam editor. Run from the workspace with python app/ming_exam_editor.py."""
import hashlib
import html
import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import gcd
from pathlib import Path
from urllib.parse import parse_qs
from uuid import uuid4

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from exam_pipeline import parse_manuscript, make_plan, compose, file_hash, InputError

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "app/examples/ming_abc"
STORE = ROOT / ".zwork/ming_exam_editor"
GENERATOR = ROOT / "app/ming_segment.py"
RUNTIME = ROOT / ".venv-ming/Scripts/python.exe"
VOICES = {"男": "A", "女": "B", "旁白": "C"}

@lru_cache(maxsize=1)
def model_version():
    model_dir = ROOT / "models/Ming-3.0-tts-0.5b"
    return {"name": "Ming-3.0-tts-0.5b", "revision": file_hash(model_dir / "model.safetensors"),
            "config":file_hash(model_dir/"config.json"), "generator": file_hash(GENERATOR),
            "adapters": {r: file_hash(ROOT / f"research/public_hsk/首尾缺字修复/{r}_best.pt") for r in "ABC"}}

def normalize(source, target):
    rate, pcm = wavfile.read(source)
    if pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("片段音频格式异常")
    g = gcd(rate, 48000)
    result = resample_poly(pcm.astype(float), 48000//g, rate//g)
    wavfile.write(target, 48000, np.clip(np.rint(result), -32768, 32767).astype("<i2"))

def resolve_segment(segment):
    key, req = segment["key"], segment["request"]
    cache = STORE / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    directory = cache / key
    meta = directory / "entry.json"
    if meta.exists():
        item = json.loads(meta.read_text(encoding="utf8"))
        audio = directory / "48k.wav"
        if item["request"] == req and audio.is_file() and file_hash(audio) == item["sha256"]:
            return dict(item,path=str(audio))
        raise ValueError(f"缓存校验失败：{key}")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        wav = work / "native.wav"
        subprocess.run([str(RUNTIME), str(GENERATOR), req["voice"], req["text"], str(wav),
                        "--seed", str(req["controls"]["seed"])], check=True, cwd=ROOT)
        receipt = json.loads(wav.with_suffix(".json").read_text(encoding="utf8"))
        if receipt["sha256"] != file_hash(wav) or receipt["text"] != req["text"] or receipt["role"] != req["voice"]:
            raise ValueError("新生成片段未通过来源核查")
        normalize(wav, work / "48k.wav")
        item = {"sha256":file_hash(work / "48k.wav"),"request":req,"generation":receipt}
        (work / "entry.json").write_text(json.dumps(item,ensure_ascii=False),encoding="utf8")
        work.rename(directory)
    return dict(item,path=str(directory / "48k.wav"))

def archived_segments():
    known = {}
    for label in ("原卷", "改后卷"):
        receipt = DEMO / (label + ".receipt.json")
        if not receipt.is_file():
            continue
        for item in json.loads(receipt.read_text(encoding="utf8"))["audio_sources"].values():
            req = item["request"]
            known[(req["text"], req["voice"], req["controls"]["seed"])] = item
    return known

def build(text, template, seed, target_rate=None):
    manuscript = parse_manuscript(text)
    model = model_version()
    default = {"seed": seed, "MAX_CACHE_LEN": 768}
    controls = {"default": default}
    archived = archived_segments()
    draft = make_plan(manuscript, template, VOICES, model, controls)
    for segment in draft["segments"]:
        req = segment["request"]
        item = archived.get((req["text"], req["voice"], seed))
        if item:
            for loc in segment["locations"]:
                controls[loc] = dict(item["request"]["controls"], source_sha256=item["source_sha256"])
    plan = make_plan(manuscript, template, VOICES, model, controls)
    index = {}
    for segment in plan["segments"]:
        req = segment["request"]
        item = archived.get((req["text"],req["voice"],seed))
        if item is None:
            index[segment["key"]] = resolve_segment(segment)
            continue
        native = ROOT / item["source"]
        audio = DEMO / "48k" / (item["source_sha256"]+".wav")
        if file_hash(native)!=item["source_sha256"] or file_hash(audio)!=item["sha256"]:
            raise ValueError("样卷归档音频校验失败")
        meta = native.with_suffix(".json")
        evidence = json.loads(meta.read_text(encoding="utf8")) if meta.is_file() else {}
        index[segment["key"]] = dict(item, request=req, path=str(audio), generation=evidence)
    if target_rate:
        from exam_tempo import apply_tempo
        if target_rate not in (180,240,300):
            raise ValueError("请选择已测试的目标语速")
        adjusted={}
        settings={loc:dict(s["request"]["controls"],target_cpm=target_rate) for s in plan["segments"] for loc in s["locations"]}
        newplan=make_plan(manuscript,template,VOICES,model,settings)
        by_location={loc:index[s["key"]] for s in plan["segments"] for loc in s["locations"]}
        for segment in newplan["segments"]:
            base=by_location[segment["locations"][0]]
            dest=STORE/"tempo"/(segment["key"]+".wav")
            dest.parent.mkdir(parents=True,exist_ok=True)
            metrics=apply_tempo(Path(base["path"]),dest,segment["request"]["text"],target_rate)
            adjusted[segment["key"]]=dict(base,request=segment["request"],path=str(dest),sha256=file_hash(dest),tempo=metrics)
        plan,index=newplan,adjusted
    folder = STORE / "exports" / uuid4().hex
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf8")
    receipt = compose(plan,index,folder / "exam.wav")
    from exam_noise import scan
    noise = []
    for segment in plan["segments"]:
        key = segment["key"]
        score, seconds = scan(Path(index[key]["path"]))
        noise.append(dict(key=key, locations=segment["locations"], score=score, seconds=seconds))
    noise.sort(key=lambda item: item["score"], reverse=True)
    (folder / "noise_review.json").write_text(json.dumps(noise, ensure_ascii=False, indent=2), encoding="utf8")
    return folder,receipt

def form():
    manuscript=(DEMO/'原卷文稿.txt').read_text(encoding='utf8')
    template=(DEMO/'模板.json').read_text(encoding='utf8')
    return f"""<h1>三音色听力制作</h1><p>本机 CPU 合成。已有相同文本、音色、种子和模型的片段会复用。首次生成长段可能需要较长时间。</p>
    <form method="post" action="/exam"><label>试题文稿<textarea name="text" rows="12">{html.escape(manuscript)}</textarea></label>
    <details><summary>播放模板</summary><textarea name="template" rows="12">{html.escape(template)}</textarea></details>
    <label>目标语速 <select name="rate"><option value="">原速</option><option>180</option><option>240</option><option>300</option></select> 字/分</label> <label>种子 <input type="number" name="seed" value="17" required></label>
    <button name="action" value="preview">预览播放顺序</button><button name="action" value="generate">合成并导出</button></form>
    <h2>单句试听</h2><form method="post" action="/single"><input name="text" placeholder="输入一句话" required><select name="voice"><option>A</option><option>B</option><option>C</option></select><label>目标语速 <select name="rate"><option value="">原速</option><option>180</option><option>240</option><option>300</option></select> 字/分</label> <button>生成单句</button></form>"""

class Editor(BaseHTTPRequestHandler):
    def page(self, body, status=200):
        body=('<!doctype html><meta charset=utf-8><title>听力制作</title><style>body{max-width:800px;margin:36px auto;font:17px/1.65 system-ui}textarea,audio{width:100%}button,input,select,textarea{padding:7px;margin:5px 0}</style>'+body).encode()
        self.send_response(status);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if self.path=="/":
            self.page(form());return
        import re
        match=re.fullmatch(r"/audio/([0-9a-f]{32})",self.path)
        if not match:self.send_error(404);return
        path=STORE/"exports"/match[1]/"exam.wav"
        if not path.is_file():self.send_error(404);return
        self.send_response(200);self.send_header("Content-Type","audio/wav");self.send_header("Content-Length",str(path.stat().st_size));self.end_headers()
        from shutil import copyfileobj
        with path.open("rb") as src:copyfileobj(src,self.wfile)
    def do_POST(self):
        origin=self.headers.get("Origin")
        if origin and origin!="http://"+self.headers.get("Host",""):
            self.send_error(403);return
        if self.path not in ["/exam","/single"]:self.send_error(404);return
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=1024*1024:raise ValueError("输入大小无效")
            fields=parse_qs(self.rfile.read(length).decode(),strict_parsing=True)
            t=fields["text"][0].strip();seed=int(fields.get("seed",["17"])[0])
            if self.path=="/single":
                if not t or len(t.splitlines())!=1:raise ValueError("请输入单行文本")
                role={v:k for k,v in VOICES.items()}[fields["voice"][0]]
                t=f"部分：试听\n题号：1\n{role}：{t}"
                template={"sections":{"试听":{"question_gap_ms":0}}}
            else:template=json.loads(fields["template"][0])
            if fields.get("action")==["preview"]:
                plan=make_plan(parse_manuscript(t),template,VOICES,{"name":"预览","revision":"preview"})
                seq=[e for e in plan["timeline"] if e["type"]=="audio"]
                self.page("<h1>播放顺序</h1><ol>"+"".join("<li>"+html.escape(e["location"])+f' · 第 {e["play"]} 遍</li>' for e in seq)+"</ol><button onclick='history.back()'>返回编辑</button>");return
            rate=fields.get("rate",[""])[0]
            folder,receipt=build(t,template,seed,int(rate) if rate else None)
            warnings=[loc for loc in receipt["timeline"] if loc["type"]=="audio" and receipt["audio_sources"][loc["key"]]["generation"].get("budget_reached")]
            note="生成步数用尽，请复核句尾："+html.escape("、".join(dict.fromkeys(x["location"] for x in warnings))) if warnings else "请试听内容和音质。"
            self.page(f"<h1>合成完成</h1><p>{note}</p><audio controls src='/audio/{folder.name}'></audio><p><a href='/audio/{folder.name}' download='听力.wav'>下载音频</a></p><button onclick='history.back()'>返回修改</button>")
        except (ValueError,KeyError,TypeError,InputError,OSError,subprocess.CalledProcessError) as err:
            self.page("<h1>未完成生成</h1><p>"+html.escape(str(err))+"</p><button onclick='history.back()'>返回修改</button>",400)

if __name__=="__main__":
    print("http://127.0.0.1:8765",flush=True)
    HTTPServer(("127.0.0.1",8765),Editor).serve_forever()
