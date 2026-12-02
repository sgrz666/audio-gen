import json,pathlib,csv,hashlib,re
out=pathlib.Path('evaluation')
groups={
'多音字':[
'银行旁边新开了一家书店。','请把行李放在座位下面。','这件事很重要，请你再说一遍。','走错路以后，我们重新看了地图。','他长大以后，想当一名老师。','这条路很长，走过去需要半个小时。','图书馆今天还开放吗？','我明天把借来的书还给你。','这里不能停车，请往前开。','他把花种在了院子里。'],
'数字规范化':[
'会议将于2026年11月21日上午9点开始。','这本书原价38元，现在打八折。','今天的气温是零下5摄氏度。','请拨打电话号码13800138000。','火车将在14:35到达三号站台。','这瓶水的容量是500毫升。','调查显示，65%的同学喜欢运动。','从这里到学校大约有2.5公里。','请翻到第108页，看第二道题。','这次比赛，他以3比2获胜。'],
'声调轻声变调':[
'你想买一把雨伞吗？','这不是我的书，是他的。','我想去看看那里的风景。','妈妈说，桌子上的葡萄很好吃。','请等一等，我马上就来。','她买了一件衣服和一本书。','你可以把这把椅子搬过去吗？','我们一起去打扫教室。','弟弟觉得这个故事很有意思。','他昨天晚上睡得很好。'],
'语气语境':[
'你已经把作业交给老师了。','你已经把作业交给老师了吗？','原来你已经把作业交给老师了！','你什么时候到北京？','难道这不是你一直想看的展览吗？','今天的天气真好啊！','请大家安静，现在开始听录音。','我以为你今天不会来了。','你的意思是，我们明天再出发？','这么短的时间，你竟然全部做完了！'],
'情绪表达':[
'别着急，我们还有时间，可以慢慢商量。','这里很安静，你可以先休息一会儿。','太好了，我们终于拿到比赛的第一名了！','听到你被录取的消息，我真为你高兴。','他搬走以后，我再也没有见过他。','准备了这么久，最后还是没能参加，真遗憾。','你明明答应过，为什么又不守约定？','请不要再打断别人说话了！','我已经收到你的消息了。','我们明天下午在门口见面。'],
'长句停顿稳定性':[
'如果明天下雨，我们就把原定在操场上举行的活动改到体育馆，请各班班长提前通知同学。','虽然这家饭店离学校比较远，但是价格合适，饭菜也不错，所以周末常有同学一起去。','老师提醒我们，回答问题之前，先认真阅读题目，再根据录音中的信息选择最合适的答案。','为了赶上早上的第一班车，他前一天晚上就收拾好了行李，还特意把闹钟提前了二十分钟。','王老师说，参加活动的同学应先在教学楼前集合，然后由工作人员带领，按小组顺序进入会场。','我原来以为学习一门语言最重要的是记住足够多的词，后来才发现，听懂别人怎样使用这些词同样重要。','这次展览不仅介绍了城市过去的生活，还通过照片和录音，让参观者了解不同年代的人们怎样工作和学习。','请注意，开往机场的公交车今天临时改道，原来在图书馆门口上车的乘客，需要到前方路口的临时站点等候。','他本来打算下课后先去图书馆还书，再去超市买东西，可是临时接到朋友的电话，只好先去车站接人。','第一次听到这个消息时，我并没有马上相信；直到第二天看到正式通知，才知道我们准备了很久的活动真的要开始了。']}
rows=[]
for cat,items in groups.items():
 for t in items:
  i=len(rows)+1;rows.append(dict(case_id=f'D{i:03d}',category=cat,text=t,source='project_authored_development',split='dev_only',target_identity=None,target_rate_cpm=None,pause_targets=[],emotion_target=None,intonation_target=None,expected_reading_notes='',expert_review_status='pending',conditions_status='draft'))
assert len(rows)==60
for i in [41,42]:rows[i-1]['emotion_target']='平静'
for i in [43,44]:rows[i-1]['emotion_target']='高兴'
for i in [45,46]:rows[i-1]['emotion_target']='悲伤'
for i in [47,48]:rows[i-1]['emotion_target']='生气'
for i,v in [(31,'陈述'),(32,'疑问'),(33,'感叹'),(34,'疑问'),(35,'反问'),(36,'感叹'),(39,'确认疑问'),(40,'感叹')]:rows[i-1]['intonation_target']=v
notes={1:'银行：háng',2:'行李：xíng',3:'重要：zhòng',4:'重新：chóng',5:'长大：zhǎng',6:'很长：cháng',7:'还开放：hái',8:'还给：huán',10:'种在：zhòng',11:'年份按年读法；日期按日历读法',14:'电话号码逐位读；一可读yāo，人工确认允许范围',15:'时间读作十四点三十五分',17:'百分之六十五',18:'二点五公里',20:'三比二'}
for i,n in notes.items():rows[i-1]['expected_reading_notes']=n+'；候选核对提示，待教师确认'
p=out/'diagnostic_cases.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
with (out/'diagnostic_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fields=['run_id','case_id','model_id','code_commit','weight_revision','reference_id','reference_sha256','adapter_revision','task_mode','control_json','seed','generation_attempt','text_normalization_version','postprocess_version','audio_path','status','failure_type','elapsed_s','peak_vram_mb','actual_spoken_characters','speech_span_s','rate_cpm','articulation_rate_cpm','content_errors','tone_review','identity_review','naturalness_score','reviewer']
with (out/'run_records.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerow(fields)
(out/'pack_version.json').write_text(json.dumps(dict(version='dev-pack-0.1',status='draft_requires_listening',diagnostic_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),cases=60),indent=2),encoding='utf-8')
print('60 diagnostic cases; empty results template written')
