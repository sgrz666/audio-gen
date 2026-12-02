from pathlib import Path
import re,base64
d=Path(__file__).resolve().parent
def enhance():
 p=d/'同题盲听.html'
 s=p.read_text(encoding='utf8')
 if 'webAudioPlay' in s:return
 folder=d/'盲听播放器录音';folder.mkdir(exist_ok=True)
 def card(m):
  key=m[1]; part=m[0]; i=iter('甲乙')
  def audio(a):
   side=next(i); name=key+'_'+side+'.wav'
   (folder/name).write_bytes(base64.b64decode(a[1]))
   return f'<div><button type="button" onclick="webAudioPlay(this)">播放{side}</button> <button type="button" onclick="stopAudio()">停止</button> <a href="盲听播放器录音/{name}" download="{name}">下载{side}录音</a><audio hidden src="data:audio/wav;base64,{a[1]}"></audio></div>'
  return re.sub(r'<audio[^>]+base64,([^"]+)"></audio>',audio,part)
 s=re.sub(r'<section data-id="([^"]+)">.*?</section>',card,s)
 s+='''<script>
let ctx,source,token=0;
function stopAudio(){token++;if(source){source.stop();source=null}}
async function webAudioPlay(button){
 stopAudio();const id=token;const label=button.textContent;
 try{ctx ||= new AudioContext();await ctx.resume();
 const bytes=Uint8Array.from(atob(button.parentElement.querySelector('audio').getAttribute('src').split(',')[1]),c=>c.charCodeAt(0));
 const buffer=await ctx.decodeAudioData(bytes.buffer);if(id!==token)return;
 source=ctx.createBufferSource();source.buffer=buffer;source.connect(ctx.destination);
 button.textContent='正在播放';source.onended=()=>{button.textContent=label;if(token===id)source=null};source.start();
 }catch(e){button.textContent='播放失败：'+e.message}}
</script>'''
 p.write_text(s,encoding='utf8')
if __name__=='__main__':enhance()
