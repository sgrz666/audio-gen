"""Measure a speech span and adjust the tempo of Chinese exam audio on CPU."""
from pathlib import Path
import av
import numpy as np
from scipy.io import wavfile

def speech_span(path):
    sr, x = wavfile.read(path)
    n = round(sr * .01)
    frames = x[:len(x)//n*n].astype(float).reshape(-1,n)
    levels = 10*np.log10(np.mean((frames/32768)**2,axis=1)+1e-12)
    active = np.flatnonzero(levels > max(-55,float(np.percentile(levels,95))-34))
    if not active.size:
        raise ValueError("未检测到有效发声")
    start = float(active[0]*n/sr)
    end = float((active[-1]+1)*n/sr)
    return end-start, start, end

def apply_tempo(source, output, text, target):
    if any(c.isascii() and c.isalnum() for c in text):
        raise ValueError("估算字速前请将数字和外文写成实际朗读形式")
    count = sum("一" <= ch <= "鿿" for ch in text)
    if not count:
        raise ValueError("缺少可计数的汉字")
    before,_,_ = speech_span(source)
    factor = target/(count*60/before)
    if not .5 <= factor <= 2:
        raise ValueError("目标超出当前单次变速试验范围")
    sr,pcm = wavfile.read(source)
    graph = av.filter.Graph()
    inp = graph.add_abuffer(sample_rate=sr,format="s16",layout="mono")
    tempo = graph.add("atempo",str(factor)); sink = graph.add("abuffersink")
    inp.link_to(tempo);tempo.link_to(sink);graph.configure()
    frame = av.AudioFrame.from_ndarray(pcm.reshape(1,-1),format="s16",layout="mono")
    frame.sample_rate=sr;frame.pts=0
    inp.push(frame);inp.push(None)
    pieces=[]
    while True:
        try: pieces.append(sink.pull().to_ndarray().ravel())
        except av.error.EOFError: break
    wavfile.write(output,sr,np.concatenate(pieces))
    span,start,end = speech_span(output)
    return dict(target_cpm=target,estimated_cpm=count*60/span,characters=count,
                first_sound_estimate_s=start,last_sound_estimate_s=end,tempo_factor=factor,
                method="FFmpeg atempo, 10ms energy frames; normalized written character count")
