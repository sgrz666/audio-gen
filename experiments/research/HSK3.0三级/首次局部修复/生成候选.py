from pathlib import Path
import subprocess,json
d=Path(__file__).resolve().parent;root=d.parents[2];jobs=[('s002','A','冰箱里还有，你爱吃就多吃几块。'),('s013','B','雨，越下越大了。我没带伞，怎么办？'),('s120','C','第二十一到三十题，听一段话，选择正确答案。每题听两次。'),('s077a','B','过去的一年，我去了中国的几十个城市，认识了很多可爱的人，遇到了很多新鲜的事。'),('s077b','B','明年，我想去其他国家旅游，了解一下不同的文化。如果问我为什么爱好旅游，我会这样回答：世界这么大，我想去看看。')]
for key,role,t in jobs:
 p=d/(key+'.wav')
 if not p.with_suffix('.json').exists():
  subprocess.run([str(root/'.venv-ming/Scripts/python.exe'),str(root/'app/ming_segment.py'),role,t,str(p),'--seed','29'],check=True)
