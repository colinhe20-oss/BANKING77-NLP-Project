"""Synchronize versioned Stage-3 status across narrative, exports and evidence."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import re, sys, subprocess, zipfile
from xml.etree import ElementTree as ET
from src.common import ROOT, read, sha, sha_bytes, write, save
from .prepare import HERE, PLAN, RUNS, CFG, fingerprint

REPORT=ROOT/'report'
RESULT=HERE/'results/summary.json'
TITLE='Stage-3 · 混淆对与编号鲁棒性'
CHECK=HERE/'checks/exports.json'


def status():
    from .train import validate_training
    from .evaluate import schedule, folder_for
    seal=fingerprint()
    cpu=read(HERE/'checks/cpu.json')
    assert cpu['inputs']==sha(PLAN/'inputs.json') and cpu['original_matches'] and cpu['tiny']['finite']
    trained=tests=val=0
    for seed in CFG['seeds']:
        for arm in CFG['arms']:
            path=RUNS/f'{arm}_s{seed}'
            if not (path/'training.json').exists(): continue
            info=validate_training(path,arm,seed,seal)
            trained+=1
            for split,condition,mode,m in schedule():
                out=folder_for(path,split,condition,mode)
                if not (out/'summary.json').exists(): continue
                s=read(out/'summary.json')
                assert s['identity']['protocol']==seal and s['identity']['adapter_sha']==info['adapter_sha']
                assert s['sha256']==sha(out/'preds.jsonl')
                if split=='test': tests+=s['metrics']['n']
                else: val+=s['metrics']['n']
    done=RESULT.exists()
    if done:
        summary=read(RESULT)
        assert (trained,tests,val)==(18,443520,36000) and summary['protocol']==seal
        for file,h in summary['tables'].items(): assert sha(RESULT.parent/file)==h
    pilot=any(read(f)['protocol']==seal for f in (HERE/'pilot').glob('*/*/passed.json'))
    phase=('已复算' if done else '等待复算' if tests==443520 else '评测中' if trained==18
           else '训练阶段' if trained else '远端预检通过' if pilot else '本地 CPU 验证通过，待远端 GPU 预检')
    launch=HERE/'checks/launch.json'
    if pilot and not trained and launch.exists():
        snapshot=read(launch)
        from .pipeline import partition
        notes=[]
        for role in ('4090','3090'):
            worker=snapshot[role]['worker']
            identity=snapshot[role]['identity']
            event=snapshot[role]['update']
            assert identity['protocol']==worker['protocol']==seal and identity['steps']==563
            assert worker['assigned']==[p.name for a,s,p in partition(role)]
            assert worker['worker']==role and worker['gpu']==identity['gpu']
            assert (event['arm'], event['seed'])==(identity['arm'],identity['seed'])
            assert 1<=event['step']<=identity['steps']
            stamp=datetime.fromisoformat(event['utc']).astimezone(timezone(timedelta(hours=8)))
            notes.append(f"{stamp:%m-%d %H:%M} RTX {role} 已运行 {event['arm']} 种子 "
                         f"{event['seed']} 至第 {event['step']}/{identity['steps']} 步")
        phase="双机启动快照（北京时间），"+'，'.join(notes)
        current=HERE/'checks/third_start.json'
        if current.exists():
            snapshot=read(current)
            assert snapshot['protocol']==seal
            assert snapshot['uuid']==read(HERE/'checks/third_device.json')['uuid']
            trained=len(set(snapshot['completed']))
            phase=f"三机进度快照（北京时间 {snapshot['at']}），{snapshot['status']}"
    label=f'{phase}。正式训练 {trained}/18，验证预测 {val:,}/36,000，测试预测 {tests:,}/443,520。'
    return label,done


def inject(path, heading, body, before=None):
    src=path.read_text(encoding='utf-8')
    h=heading+' '+TITLE
    block=h+'\n\n'+body.strip()+'\n\n'
    if h in src:
        a=src.index(h)
        end=src.index(before,a) if before else len(src)
        src=src[:a]+block+src[end:]
    elif before:
        assert src.count(before)==1
        src=src.replace(before,block+before)
    else:
        src=src.rstrip()+'\n\n'+block
    write(path,src.rstrip()+'\n')


def export_check(label):
    md=(REPORT/'REPORT_DRAFT.md').read_text(encoding='utf-8')
    txt=(REPORT/'NLP_Project_Report.txt').read_text(encoding='utf-8')
    imgs=[(REPORT/m).resolve() for m in re.findall(r'^!\[.*?\]\((.*?)\)$',md,re.M)]
    with zipfile.ZipFile(REPORT/'NLP_Project_Report.docx') as z:
        doc=ET.fromstring(z.read('word/document.xml'))
        body=''.join(t.text or '' for t in doc.findall('.//{*}t'))
        rels={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(z.read('word/_rels/document.xml.rels'))}
        ids=[next(v for k,v in x.attrib.items() if k.endswith('}embed')) for x in doc.findall('.//{*}blip')]
        assert [sha_bytes(z.read('word/'+rels[k])) for k in ids]==[sha(x) for x in imgs]
    for term in (label,'4,159','4,502','PairRemap','Random','1,320','443,520','479,520','79.84%','79.31%'):
        assert all(term in t for t in (md,body,txt)), term
    if label.startswith('已复算'):
        for term in ('74.65','65.02','33.56','27.52','20,467','6.36','8.38','附录 A','定向误判'):
            assert all(term in t for t in (md,body,txt)), term
        assert len(re.findall(r'^\| (T|HN_C|Random|Pair|Remap|PairRemap) \| 4[234] \|',md,re.M))==18
    for p in ('README.md','EXPERIMENT_TRACKER.md','report/VIDEO_SCRIPT.md'):
        text=(ROOT/p).read_text(encoding='utf-8')
        assert label in text
        if label.startswith('已复算'):
            assert all(t in text for t in ('74.65','65.02','6.36','8.38'))
    return dict(status=label,figures=len(imgs),image_hashes=[sha(x) for x in imgs],
                exports={f:sha(REPORT/f) for f in ('REPORT_DRAFT.md','NLP_Project_Report.docx','NLP_Project_Report.txt','VIDEO_SCRIPT.md')})


def sync():
    label,done=status()
    if done:
        from .publication import publish
        publish(label,read(RESULT))
    else:
        pending(label)
    subprocess.run([sys.executable,'-B',str(REPORT/'build_docx.py')],check=True,cwd=ROOT)
    verified=export_check(label)
    save(CHECK,verified)
    print(label,verified['figures'],'embedded figures verified')


def pending(label):
    draft=REPORT/'REPORT_DRAFT.md'
    if '## 6. 动态编号' in draft.read_text(encoding='utf8'):
        raise RuntimeError('Completed report detected. Restore verified results before syncing.')
    overview=('**'+label+'**\n\n'
        '比较 T、HN_C、Random、Pair、Remap、PairRemap，种子 42、43、44。原映射测 G 和 P，三套换编号与三套换行序只测 P。'
        '测试集始终为 3,080 题，重复预测不增加独立样本数。')
    if (HERE/'checks/launch.json').exists():
        overview+=(' RTX 4090 承担种子 42 全部及种子 44 的四组主对照，RTX 3090 承担种子 43 全部及种子 44 的 HN_C、Random。'
                   '种子 44 的部分负类对照跨设备。原映射留在训练卡上，T_s42 的六套扰动可由 3090 训练机协助。'
                   '第三台 RTX 3090 分担 11 个模型的扰动评测，目标 203,280 条，原训练卡复核后再合并。'
                   '4090 可并行评测已完成模型的原映射，FP32 评测批量在本轮指定 4090 上为 32、3090 上为 8，抽检要求预测一致且概率最大绝对差不超过 0.0001，临界题逐题复核。'
                   '未通过的条件退回原路径。批量均摊耗时与单题延迟分开解读。')
    guide='[实验协议与运行步骤](extensions/stage3/README.md) · [阶段配置](extensions/stage3/config.json) · [联合训练流程图](report/figures/method_stage3.png)'
    inject(ROOT/'README.md','##',overview+'\n\n'+guide,'## 本次结果与报告入口')
    inject(ROOT/'EXPERIMENT_TRACKER.md','##',overview+'\n\n'+guide)
    text=overview+"""

**选择混淆对。** 旧 T 的验证集上，若一个真实类别至少两次被判为同一个错误类别，就选出现次数最多的错误类别作为竞争者，并列取较小的原始标签 ID。33 个源类覆盖 4,159 条训练样本，测试分母为 1,320 题。该集合与原 15 个困难类分别统计。Random 对相同样本随机指定负类，Pair 使用定向负类。

**完整路径间隔。** 正、负得分均为两位数字与右括号的全词表对数概率之和。Pair 在树损失上叠加 0.5 × softplus(1 + 负类得分 − 正类得分)，两条路径共同反向传播。没有合格竞争者时只计算树损失。

**改变编号。** Remap 每个种子对 4,502 条训练样本重新分配 77 个编号，保留各意图行序和其余 4,501 条样本的原始编号。PairRemap 先选择语义竞争对，再同步改变提示、正确编号和竞争编号。评测将概率向量和预测转回语义标签。

![方法图 C　混淆对、动态编号与联合训练的比较设计](figures/method_stage3.png)

**判读规则。** 检查定向误判减少后究竟改对了多少题，以及多少题转成其他错误。对换号和换行序分别报告准确率及一致率，同时检查原始成绩。原测试集已用于前期分析，新增比较按探索性分析报告。计划累计 479,520 条验证及测试预测。"""
    text+='\n\n'+'本节记录设计与进度。以下主结论仅依据已完成的前两阶段实验。'
    inject(draft,'## 6.',text,'## 7. 局限性、结论与展望')
    script=label+'\n\n展示联合方法图时，先解释混淆类别对，再说明如何同时换掉提示与目标编号。'
    script+='当前只展示设计，暂不宣称准确率或鲁棒性有提升。'
    inject(REPORT/'VIDEO_SCRIPT.md','##',script)
if __name__=='__main__':
    sync()
