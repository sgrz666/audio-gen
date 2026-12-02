"""Observe shutdown after the local verification gates finish."""
import datetime, json, socket, time
from pathlib import Path
p=Path(__file__).resolve().parent
while not ((p/"最终保全验收.json").exists() and (p/"本轮训练成果逐文件恢复校验.json").exists()):
    time.sleep(30)
misses=0
while True:
    try:
        with socket.create_connection(("gpu-host.example.invalid",51616),timeout=8):pass
        misses=0
    except ConnectionRefusedError:
        misses+=1
    except OSError:
        misses=0
    if misses>=3:
        (p/"关机后连接核实.json").write_text(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),port=51616,consecutive_refusals=misses,scope="SSH endpoint; console billing not queried"),indent=2),encoding="utf8")
        break
    time.sleep(20)
