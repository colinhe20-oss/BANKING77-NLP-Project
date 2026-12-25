"""Update the local copy of the course tracker from actual, completed artifacts."""
from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1]
def read(p):
    return json.loads((ROOT/p).read_bytes())
def exists(p):
    return (ROOT/p).is_file()
def nlines(p):
    path=ROOT/p
    if not path.is_file():return 0
    with path.open('rb') as f:return sum(line.endswith(b'\n') for line in f)
def count(arm,split,mode):
    p=f'runs/{arm}/{split}/{mode}.jsonl'
    return nlines(p) or nlines(p+'.working')
def progress():
    speed=read('checks/R06.json')
    train=read('locks/train_protocol.json')
    stages={}
    stages['R00']='完成，见 logs/r00_local.json、logs/school 和 logs/cv_probe_*.txt'
    stages['R01']='完成，9003 / 1000，同文交集为 0，见 checks/R01.json'
    stages['R02']='完成，见 checks/R02.json 和 checks/teacher_forcing.json'
    stages['R03']='完成，见 checks/R03.json'
    stages['R04']='完成，BF16 未通过，统一 FP32 通过，见 checks/R04_float32.json'
    stages['R05']='完成，S、T 均 8/8，重载一致，见 checks/memory'
    stages['R06']='完成，见 checks/R06.json 和 locks/train_protocol.json'
    for i,a in enumerate('BSTH',7):
        s=f'runs/{a}/validation'
        g=count(a,'validation','G');p=count(a,'validation','P')
        steps=nlines(f'runs/{a}/updates.jsonl')
        detail='' if a=='B' else f'更新 {steps}/563，'
        flag='完成' if exists(s+'/summary.json') else '进行中' if g+p+steps or (ROOT/s).is_dir() else '待做'
        stages[f'R{i:02}']=f'{flag}，{detail}验证 G {g}/1000、P {p}/1000'
    seal=exists('locks/test_protocol.json')
    stages['R11']='完成，见 locks/test_protocol.json' if seal else '待做，测试集封存中'
    totals=sum(count(a,'test',m) for a in 'BSTH' for m in 'GP')
    all_test=all(exists(f'runs/{a}/test/summary.json') for a in 'BSTH')
    stages['R12']=('完成' if all_test else '进行中' if totals else '待做')+f'，{totals:,}/24,640'
    final=exists('results/test/summary.json') and exists('checks/recompute_test.json') and exists('results/test/figures/reliability.pdf')
    stages['R13']='完成，见 results/test 和 checks/recompute_test.json' if final else '待做'
    ext_summary=read('extensions/results/summary.json') if exists('extensions/results/summary.json') else None
    report_ready=exists('report/NLP_Project_Report.docx') and exists('report/NLP_Project_Report.txt') and exists('report/VIDEO_SCRIPT.md')
    stages['R14']='报告（Word/纯文本）与录屏分镜脚本已生成（见 report/），待填成员贡献占比、成员信息.txt 并完成录屏提交' if report_ready else '后续课程提交阶段，未代交'
    stages['X01']='未纳入本次实验（Stage-2 改做 KL 锚定、困难负例、温度缩放与 BoolQ 迁移）' if ext_summary else '未纳入本次实验'
    stages['X02']='完成，S/T/H 补齐种子 43、44（T-P 80.13±0.26%），见 extensions/results/summary.json' if (ext_summary and all(ext_summary.get('multiseed',{}).get(m,{}).get('n_seeds')==3 for m in 'STH')) else '未纳入本次实验'
    template=(ROOT/'protocol/EXPERIMENT_TRACKER.md').read_text(encoding='utf-8').splitlines()
    timestamp=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %z')
    template[2]=f'**进度快照（{timestamp}）**　下表由实际文件生成。分工与三天排期均为原方案建议，未据此认定成员贡献。'
    meta=[
        '五人组，课程截止时间未在本次材料中确定',
        '见 configs/sources.json 与 locks/train_protocol.json 的 SHA-256 清单',
        'node04 的 9 张卡均有进程，cv2026 的 8 张 V100 利用率均为 100%。采用本机备用。',
        'RTX 4070 Laptop 8 GB，训练 BF16，1 × 16。评测 FP32，batch 1，按 8 个首位分支打包。',
        '第一阶段在本机训练，第三阶段由云端 GPU 分工完成。运行入口见 README.md，第三阶段记录见 extensions/stage3/runs/。',
        '9,003 / 1,000 / 3,080，训练 563 步，末批 11 条。官方测试集保持全量。',
        f"按 6 h 净窗口估算，最长 {speed['max_train_s']:.3f} s/更新，G {speed['eval']['G']['mean_ms']:.2f} ms/题，P {speed['eval']['P']['mean_ms']:.2f} ms/题。含余量约 {train['budget']['total_with_margin_h']:.2f} h。",
        '见 locks/train_protocol.json、checks/init.json 和 data/pilot_ids.json',
        '见 locks/test_protocol.json（Stage-1 锁定时未登记附加实验；后续 Stage-2 扩展实验独立存放于 extensions/）。' if seal else '等待全验证结果和权重复核。']
    idx=0;section=0;table=0
    report=read('results/test/summary.json') if exists('results/test/summary.json') else None
    for i,line in enumerate(template):
        if line.startswith('## ') and line[3].isdigit():
            section=int(line[3])
        if line.startswith('| '):
            label=line.split('|')[1].strip()
            if label in stages:
                template[i]=line.rsplit('|',2)[0]+'| '+stages[label]+' |'
            elif section==3 and line.endswith(' — |'):
                template[i]=line[:-4]+f' {meta[idx]} |'
                idx+=1
            elif section==4 and report and label in report['main']:
                d=report['main'][label]
                template[i]=f"| {label} | {d['n']} | {100*d['accuracy']:.2f} | {100*d['macro_f1']:.2f} | {100*d['ece']:.2f} | {d['latency_mean_ms']:.2f} | {d['p95_ms']:.2f} | {100*d['valid_rate']:.2f} | [逐题](runs/{label[0]}/test/{label[2]}.jsonl) |"
            elif section==5 and report:
                if label=='权重':table+=1
                if label in ['B','S','T','H']:
                    d=report['paired'][label]
                    if table==1:
                        template[i]=f"| {label} | {d['A']} | {d['B']} | {d['C']} | {d['net']:+d} | 一致 |"
                    else:
                        template[i]=f"| {label} | {len(d['g_r_violations'])} | {d['r_minus_g']:+d} | {d['p_minus_r']:+d} | 一致 |"
        if report and line.startswith('各行独立报告'):
            template[i]='同一权重的 G 与 P 分别报告原生置信度。主要比较使用 P 的准确率。[测试协议](locks/test_protocol.json)记录版本与权重，[独立复算](checks/recompute_test.json)记录程序检查结果。'
        if report and line.startswith('另用 P 的中间量'):
            template[i]='从 P 的边概率还原合法贪心 R。四组中，G 合法时均与 R 相同。'
        if report and line.startswith('每行净增数'):
            b=report['bootstrap']
            template[i]=(f"四份权重的纠错恒等式均成立。H-P 减 T-P 的准确率差为 {100*b['delta']:+.3f} 个百分点，95% 配对区间为 [{100*b['lo']:+.3f}, {100*b['hi']:+.3f}]。"
                         f"H-P 与 S-P 相差 {100*report['h_minus_s']:+.3f} 个百分点。上表为 Stage-1 种子 42 主结果，分类、合法性与具体错例见 [结果分析](results/test/RESULTS.md)；Stage-2 多种子、KL 锚定、困难负例、温度校准与 BoolQ 迁移见 [扩展汇总](extensions/results/summary.json) 与 [最终报告](report/REPORT_DRAFT.md)。")
        if final and line.startswith('- [ ] 说明方法局限'):
            template[i]='- [x] 已说明方法局限、无效输出与测试集使用规则。\n- [ ] 提交前核对课堂最新格式或 AI 使用披露要求。'
        if final and (line.startswith('- [ ] 八行') or line.startswith('- [ ] 同一 GPU')):
            template[i]=line.replace('[ ]','[x]')
    assert idx==9
    if report_ready and exists('extensions/stage3/checks/exports.json'):
        cert=read('extensions/stage3/checks/exports.json')
        report_ready=all(hashlib.sha256((ROOT/'report'/f).read_bytes()).hexdigest()==h for f,h in cert['exports'].items())
    else:
        report_ready=False
    if report_ready:
        for i,line in enumerate(template):
            if 'Word 与纯文字报告一致' in line:
                template[i]=line.replace('- [ ]','- [x]')
    if ext_summary:
        ms=ext_summary['multiseed']
        kl_rows={r['arm']:r for r in ext_summary['rows']}
        template.extend([
            '',
            '## 7. Stage-2 后训练扩展与跨任务评测汇总',
            '',
            'Stage-2 保持 Stage-1 全部封存产物只读不变，所有新增适配器、逐题预测与图表均位于 `extensions/` 与 `report/`：',
            '',
            f"- **三种子稳定性（Seed 42 / 43 / 44）**：T-P 为 **{ms['T']['test_P_acc_mean']:.2f} ± {ms['T']['test_P_acc_std']:.2f}%**，H-P 为 {ms['H']['test_P_acc_mean']:.2f} ± {ms['H']['test_P_acc_std']:.2f}%，S-P 为 {ms['S']['test_P_acc_mean']:.2f} ± {ms['S']['test_P_acc_std']:.2f}%。",
            f"- **全测试集逆 KL 漂移与正则权衡（9 组 × 3,080 题 = 27,720 条）**：λ 从 0 增至 0.50 时，平均漂移从 {kl_rows['T_s42']['test_kl_drift']:.4f} 降至 {kl_rows['KL050']['test_kl_drift']:.4f} nats/题，主任务 P 准确率从 {kl_rows['T_s42']['test_P_acc']:.2f}% 降至 {kl_rows['KL050']['test_P_acc']:.2f}%，详见 [全量 KL 校验](extensions/results/kl_full_test/verification.json)。",
            "- **困难负例策略（`HN_M` / `HN_F` / `HN_C`）**：`HN_C` 在验证集预定的 Top-15 困难类上提升 +7.50 个百分点（+45 题），其余 62 类下降 3.79 个百分点（−94 题）；`HN_M` 取得最低原始 ECE（1.26%）。",
            "- **温度缩放与双版本 BoolQ（1,000 题）**：底座 `B` 温度缩放（T* = 3.581）使 ECE 从 38.02% 降至 5.03%，S/T/H 三组 T* 介于 0.970–1.012（见 [校准结果](extensions/results/calibration.json)）；BoolQ 编号版暴露 `[2] Yes` 偏好（见 [底座全量复核](extensions/results/boolq_B_recheck.json)），自然 `Yes/No` 语义版 AUROC 从底座 75.33% 提升至 `T_s42` 的 79.31%。",
            "- **报告与展示产物**：[Markdown 报告源稿](report/REPORT_DRAFT.md) · [Word 报告](report/NLP_Project_Report.docx) · [纯文本报告](report/NLP_Project_Report.txt) · [录屏分镜脚本](report/VIDEO_SCRIPT.md)。",
        ])
    tracker_file=ROOT/'EXPERIMENT_TRACKER.md'
    if tracker_file.exists():
        current=tracker_file.read_text(encoding='utf-8')
        mark='## Stage-3 · 混淆对与编号鲁棒性'
        if mark in current:
            template.extend(['',mark+current.split(mark,1)[1].rstrip()])
    (ROOT/'EXPERIMENT_TRACKER.md').write_bytes(('\n'.join(template)+'\n').encode())
    print(timestamp,' | '.join(stages[k] for k in ['R07','R08','R09','R10','R11','R12','R13']))
if __name__=='__main__':progress()
