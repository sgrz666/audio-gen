"""Independently restore all new training artifacts from the final local archives."""
import hashlib, importlib.util, json, subprocess, tarfile, time
from pathlib import Path, PurePosixPath
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("arch",here/"流式归档.py")
arch=importlib.util.module_from_spec(spec);spec.loader.exec_module(arch)
root="/root/autodl-tmp/hh2"
target=here/"本轮训练与验证成果"
target.mkdir(exist_ok=True)
all_files={}
for family in ["tiny_training_1129","tiny_lora_1129"]:
    receipt=arch.out/("root_autodl-tmp_hh2__final_"+family+".receipt.json")
    while not receipt.exists():time.sleep(15)
    raw=subprocess.check_output(arch.ssh+["cd "+root+" && find "+family+" -type f -print0 | sort -z | xargs -0 sha256sum --zero"])
    expected={entry[66:].decode():entry[:64].decode() for entry in raw.split(b"\0") if entry}
    archive=receipt.with_name(receipt.name.replace(".receipt.json",".tar.gz"))
    with tarfile.open(archive,"r|gz") as tar:
        found={}
        for member in tar:
            path=PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts or path.parts[0]!=family:
                raise ValueError(member.name)
            local=target.joinpath(*path.parts)
            local.parent.mkdir(exist_ok=True,parents=True)
            scratch=local.with_suffix(local.suffix+".partial")
            digest=hashlib.sha256()
            with tar.extractfile(member) as source,scratch.open("wb") as dest:
                while block:=source.read(1048576):
                    digest.update(block);dest.write(block)
            if digest.hexdigest()!=expected[member.name]:raise ValueError(member.name)
            scratch.replace(local);found[member.name]=digest.hexdigest()
    if found!=expected:raise RuntimeError("file list mismatch "+family)
    all_files.update(found)
(here/"本轮训练成果逐文件恢复校验.json").write_text(json.dumps(all_files,ensure_ascii=False,indent=2),encoding="utf8")
print("verified restored files",len(all_files),flush=True)
