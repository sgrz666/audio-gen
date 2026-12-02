from pathlib import Path
import csv,json,statistics as st
from docx import Document
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
d=Path(__file__).parent;rows=list(csv.DictReader((d/'ABC逐条实测.csv').open(encoding='utf-8-sig')));assert len(rows)==len({(r['role'],r['case'],r['seed'],r['boundary']) for r in rows})==144
table=[['音色','无句号：全文','有句号：全文','有句号：首字','有句号：末三字','有句号：最近音色正确']]
for v in 'ABC':
 groups=[[r for r in rows if r['role']==v and r['boundary']==b] for b in '01'];assert all(len(g)==24 for g in groups)
 def count(g,k):return f"{sum(int(x[k]) for x in g)}/24"
 g=groups[1];table.append([v,count(groups[0],'exact'),count(g,'exact'),count(g,'first'),count(g,'last3'),f"{sum(x['nearest']==v for x in g)}/24"])
dest=Path('delivery/11月16日阶段汇报')
doc=Document(dest/'阶段进展与人工盲听.docx');anchor=next(p for p in doc.paragraphs if p.text.startswith('技术来源'));anchor.insert_paragraph_before('三种音色的首次生成回归验证','Heading 3')
intro='8 道题 × 3 个种子 × 2 种参考边界 × 3 个音色，共 144 条。沿用 B 音色已有 42 条，新增 102 条；同一对照组只改变参考录音转写末尾的句号。A 参考原有句号，基线为移除该句号。'
anchor.insert_paragraph_before(intro);t=doc.add_table(rows=0,cols=6);t.style='Light Shading Accent 1'
for rr in table:
 for c,v in zip(t.add_row().cells,rr):c.text=v
anchor._p.addprevious(t._tbl);anchor.insert_paragraph_before('指标为 SenseVoice 转写和 ERes2Net 相对声纹匹配。表内分母是生成次数，同一文本的多个种子共享题目。人工听审的既往结论和本批机器回归结果分开记录。');doc.save(dest/'阶段进展与人工盲听_ABC验证.docx')
p=Presentation(dest/'阶段进展与人工盲听.pptx');s=p.slides.add_slide(p.slide_layouts[6]);W,H=p.slide_width,p.slide_height
def box(x,y,w,h,text,size,bold=False):
 f=s.shapes.add_textbox(int(x*W),int(y*H),int(w*W),int(h*H)).text_frame;f.word_wrap=True;f.text=text
 for par in f.paragraphs:par.font.name='微软雅黑';par.font.size=Pt(size);par.font.bold=bold;par.font.color.rgb=RGBColor.from_string('006F70' if bold else '19364B')
box(.05,.07,.90,.1,'三个目标音色均完成首次生成回归验证',27,True);box(.05,.22,.90,.15,intro,16)
tab=s.shapes.add_table(4,6,int(.05*W),int(.41*H),int(.9*W),int(.33*H)).table
for i,rr in enumerate(table):
 for j,v in enumerate(rr):
  c=tab.cell(i,j);c.text=v;c.text_frame.paragraphs[0].font.size=Pt(13)
box(.05,.8,.91,.14,'机器复核针对首字、全文、句尾与音色。自然度、颤音和长段稳定性仍需单独评价。',15)
ids=p.slides._sldIdLst;ids.insert(13,ids[-1]);p.save(dest/'阶段进展与人工盲听_ABC验证.pptx')
print(table)
