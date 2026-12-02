"""按题本列出需要听审的词位。用法：python scripts/check_exam_readings.py 题本.json"""
import csv,json,re,sys
from pathlib import Path
rules=[
 ('还的语义',r'还','结合前后台词判定：归还、偿还读 huán；仍然、另外读 hái；“还书”与“还书写了”不能只按相邻字符判定。'),
 ('递进结构',r'越[^，。！？；\n]{0,16}?越','听两处“越”分别与后面的成分是否连贯；允许自然主谓边界，不能只凭停顿时长判错。'),
 ('逗号前尾音',r'[^，。！？；\s][，,]','核听逗号前末音节是否完整，区别片内停连和真正的片段拼接点。'),
 ('按词义定音',r'要求|要挟|银行|行李|步行|举行|年假|曲子|音乐|重新|归还|还书|还有|还要|还需要|看着|着急|睡着','先读完整词。要求 yāoqiú；行李 xíngli；银行 yínháng；年假 jià；曲子 qǔzi；看着我笑的着读轻声 zhe。'),
 ('不的连读',r'不','确定后一个音节的词义和本调：第四声前通常读 bú，其余通常读 bù；正反问和可能补语另审。'),
 ('一的连读',r'一|第[0-9]+','一般数量短语：第四声前 yí，一二三声前 yì；序数、数列、逐位读号另判。'),
 ('轻声',r'名字|儿子|朋友|的时候|东西|看着|了','区分词义和语法功能，复听轻声音节是否听得清。'),
 ('上声相连',r'可以|你好|雨水|小组|请把|管理','相邻两个第三声在同一变调域内前字通常读升调；较长组合按语义分组。')]
def scan(path):
 for key,role,text in json.loads(path.read_text(encoding="utf-8-sig")):
  for kind,pattern,tip in rules:
   for m in re.finditer(pattern,text):
    yield [str(path),key,role,text,m.start(),m.group(),kind,tip]
if __name__=='__main__':
 writer=csv.writer(sys.stdout);writer.writerow(['题本','片段','角色','原文','字符位置从0起','命中','类型','复核方法'])
 for path in map(Path,sys.argv[1:]):writer.writerows(scan(path))
