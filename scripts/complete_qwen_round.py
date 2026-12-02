"""Continue the authorized round after verified downloads, without changing conditions."""
import datetime,json,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'evaluation/monday/qwen17'
def status(stage,**extra):
    record={'stage':stage,'updated_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),**extra}
    (O/'execution_status.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
def run(args,log):
    with (O/log).open('w',encoding='utf-8') as f:
        subprocess.run(args,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
    status('waiting_for_two_verified_weights',download_session=61639)
    deadline=time.monotonic()+5400
    while True:
        try:
            receipt=json.loads((O/'weight_verification.json').read_text())
            ready={r['file'] for r in receipt if r['verified']}=={'model.safetensors','speech_tokenizer/model.safetensors'}
        except (FileNotFoundError,json.JSONDecodeError):ready=False
        if ready:break
        if time.monotonic()>deadline:raise TimeoutError('Verified downloads not ready after 90 minutes; no inference started')
        time.sleep(5)
    status('waiting_for_idle_gpu',criterion='Three checks 10 s apart: utilization <= 10 percent and used memory <= 4000 MiB. Operational guard, not a quality filter.')
    idle=0;gpu_deadline=time.monotonic()+5400
    while idle<3:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits','--id=0'],text=True).strip()
        values=raw.split(',');util=float(values[0]);memory=float(values[1])
        with (O/'gpu_before_run.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'time':datetime.datetime.now().astimezone().isoformat(),'raw':raw,'idle':util<=10 and memory<=4000})+'\n')
        idle=idle+1 if util<=10 and memory<=4000 else 0
        if time.monotonic()>gpu_deadline:raise TimeoutError('GPU remained busy for 90 minutes; no inference started; other processes left untouched')
        if idle<3:time.sleep(10)
    status('inference_running')
    run([sys.executable,'scripts/run_monday_qwen.py'],'run.log')
    status('generation_process_exited_verification_running',generation_exit_code=0)
    run([sys.executable,'scripts/summarize_monday_audio.py','--run-dir','evaluation/monday/qwen17'],'summary_run.log')
    run([sys.executable,'scripts/check_monday_signal.py','--run-dir','evaluation/monday/qwen17'],'signal_run.log')
    # ASR runs only after inference has exited, keeping its CPU load out of timing.
    status('asr_running')
    run([sys.executable,'scripts/transcribe_monday_audio.py','--model-dir','models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17','--run-dir','evaluation/monday/qwen17'],'asr_run.log')
    run([sys.executable,'scripts/build_asr_screening.py','--run-dir','evaluation/monday/qwen17'],'screening_run.log')
    summary=json.loads((O/'summary.json').read_text(encoding='utf-8'))
    status('machine_checks_finished_human_review_pending',attempted=summary['attempted'],generated=summary['generated_and_wav_verified'],failed=summary['runtime_failed'],missing=summary['missing'])
except Exception:
    status('stopped_with_error',error=traceback.format_exc());raise
