import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from exam_noise import scan
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('files',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 files=[j for x in a.files for j in (sorted(x.glob('*.wav')) if x.is_dir() else [x])]
 rows=sorted([(str(x),*scan(x)) for x in files],key=lambda row:-row[1])
 with a.output.open('w',newline='',encoding='utf-8-sig') as o:w=csv.writer(o);w.writerow(['文件','100ms窄带得分','建议复听起点秒']);w.writerows(rows)
