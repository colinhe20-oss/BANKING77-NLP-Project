"""Write result notes from the measured table only. This is not a submission document."""
import argparse,csv
from datetime import datetime
from .independent import load,records,ROOT

def pct(x,d=2):return f'{100*x:.{d}f}%'
def pp(x,d=3):return f'{100*x:+.{d}f}'
def safe(x):return str(x).replace('|',r'\|').replace('\n',' ').replace('\r',' ').replace('<','&lt;').replace('>','&gt;')

def describe_runtime(add):
    """Keep the single-GPU elapsed time separate from the sum of timed regions."""
    start=datetime.fromisoformat(load('locks/train_protocol.json')['timestamp'])
    stop=datetime.fromisoformat(load('runs/H/test/P.done.json')['utc'])
    elapsed=(stop-start).total_seconds()
    compute=sum(load(f'runs/{a}/training.json')['compute_s'] for a in 'STH')
    timed={}
    for s in ('validation','test'):
        measures=load(f'results/{s}/summary.json')['main']
        timed[s]=sum(m['latency_mean_ms']*m['n']/1000 for m in measures.values())
    estimate=load('locks/train_protocol.json')['budget']['total_with_margin_h']
    add(f"从训练协议锁定到最后一个测试文件写完，实际经过 **{elapsed/3600:.2f} 小时**，含中间检查、加载与写盘。事先含 25% 余量的预算为 {estimate:.2f} 小时。三次训练更新合计 {compute/60:.2f} 分钟，验证和测试的逐题计时分别合计 {timed['validation']/60:.2f} 与 {timed['test']/60:.2f} 分钟。这些计时均不含最初的环境准备与小规模验证。")
    add()
    telemetry='logs/telemetry.jsonl'
    if (ROOT/telemetry).is_file():
        t0=datetime.fromisoformat(load('locks/test_protocol.json')['timestamp'])
        points=[p for p in records(telemetry) if t0<=datetime.fromisoformat(p['time'])<=stop and 'gpu_query_error' not in p]
        active=[p for p in points if p.get('clocks_event_reasons.sw_thermal_slowdown')=='Active'
                or p.get('clocks_event_reasons.hw_thermal_slowdown')=='Active']
        if active:
            add(f'测试期间的[显卡抽查记录](../../logs/telemetry.jsonl)里，有 {len(active)} 个采样时刻显示温控降频。抽查无法测出持续时间或影响了多少题。表中保留全部实测延迟，各方法之间几毫秒的差异不足以单独证明算法加速。')
            add()

def describe_classes(add,stats):
    """Explain which true intents contributed to the prespecified H-P vs T-P gap."""
    with (ROOT/'results/test/per_item.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    mapping=load('data/mapping.json')
    findings=[]
    for item in mapping:
        index=item['label_id']
        subset=[r for r in rows if int(r['label_id'])==index]
        assert len(subset)==40 and all(r['label']==item['label_name'] for r in subset)
        hits={a:{r['id'] for r in subset if int(r[a+'-P'])==index} for a in 'STH'}
        win=len(hits['H']-hits['T'])
        loss=len(hits['T']-hits['H'])
        findings.append((win-loss,index,item['label_name'],*[len(hits[a]) for a in 'STH'],win,loss))
    assert len(findings)==77
    assert sum(v[-2] for v in findings)==stats['bootstrap']['wins']
    assert sum(v[-1] for v in findings)==stats['bootstrap']['losses']
    for k,arm in enumerate('STH',3):
        assert sum(v[k] for v in findings)==stats['main'][arm+'-P']['correct']
    up=sorted((t for t in findings if t[0]>0),key=lambda t:(-t[0],t[1]))
    down=sorted(t for t in findings if t[0]<0)
    add('## 哪些意图的错答增多或减少')
    add()
    add(f'按真实意图拆开 H-P 与 T-P 的差异，H 在 {len(down)} 类上少答对，在 {len(up)} 类上多答对，其余 {77-len(up)-len(down)} 类正确数相同。每类只有 40 题。下表分别列出净减少和净增加最多的三类，同差值按编号选取。仅用于描述这批错例，不能据此认定有稳定的类别效应。')
    add()
    add('| 真实类别 | S-P 对 | T-P 对 | H-P 对 | 仅 H 对 | 仅 T 对 | H−T 净增 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for delta,i,name,s,t,h,w,l in down[:3]+up[:3]:
        add(f'| [{i+1:02d}] {name} | {s}/40 | {t}/40 | {h}/40 | {w} | {l} | {delta:+d} |')
    add()
    add('“仅 H 对”和“仅 T 对”只比较这两种方法。其余类别见[逐类统计](class_metrics.csv)，错答去向见[混淆计数](confusions.csv)。')
    add()

def write_note(split):
    stats=load(f'results/{split}/summary.json')
    table=stats['main'];pairs=stats['paired']
    test=split=='test'
    n=stats['n']
    label='官方测试集' if test else '训练池留出的验证集'
    out=[]
    def add(t=''):out.append(t)
    add('# BANKING77 结构化决策实验结果' if test else '# BANKING77 验证记录')
    add()
    add(f'{label}含 {n:,} 道问题。Qwen3-0.6B 的 4 套权重各用 2 种方式回答同一批问题，共得到 {n*8:,} 条逐题记录。每行分母均为 {n:,}。数据划分种子为 2026，训练种子为 42。')
    add()
    if test:
        b=stats['bootstrap']
        assert b['n']==3080 and b['replicates']==10000 and b['seed']==2026
        sign='区间下界高于零，本次固定模型在该测试样本上支持 H 相对 T 的准确率提升。' if b['lo']>0 else ('区间上界低于零，本次固定模型在该测试样本上支持 H 相对 T 的准确率下降。' if b['hi']<0 else '区间包含零，当前证据不足以确认 H 与 T 存在稳定的准确率差异。')
        add('## 核心比较')
        add()
        add('H、T、S 分别对合法概率惩罚项赋予权重 0.25、0、1。三组都用 P 比较 77 个完整编号的概率，先检验加入部分惩罚能否提高分类准确率。')
        add()
        add(f"**H-P 为 {pct(table['H-P']['accuracy'])}，T-P 为 {pct(table['T-P']['accuracy'])}，相差 {pp(b['delta'])} 个百分点。** "
            f"两者在同一问题上配对，H 独自答对 {b['wins']} 题，T 独自答对 {b['losses']} 题，另有 {b['ties']:,} 题同对或同错。"
            f"按问题 ID 做 10,000 次配对 bootstrap（种子 2026，每次有放回抽取 3,080 个 ID），95% 百分位区间为 [{pp(b['lo'])}, {pp(b['hi'])}] 个百分点。{sign}")
        add()
        rel='与 H-P 的正确数相同' if stats['h_minus_s']==0 else f"H-P 相对它变化 {pp(stats['h_minus_s'])} 个百分点"
        add(f"强基线 S-P 的准确率为 {pct(table['S-P']['accuracy'])}，{rel}。"
            "上面的区间只反映这批测试问题的抽样波动。每种训练目标只有一次训练，无法据此估计换种子的波动。")
        if (ROOT/'results/test/FINDINGS.md').is_file():
            add()
            add('[阅读结果解读](FINDINGS.md)，查看训练目标如何影响合法概率、校准和具体错答。')
        add()
        add('| H-P 减去比较项 | 准确率差（百分点） | Macro-F1 差（百分点） | ECE 差（百分点） |')
        add('|---|---:|---:|---:|')
        for cmp in ['T-P','S-P']:
            add('| '+cmp+' | '+' | '.join(pp(table['H-P'][k]-table[cmp][k]) for k in ['accuracy','macro_f1','ece'])+' |')
        add()
    else:
        add('此表用于核验四个固定检查点、输入与计时规则。三组都按单轮末尾的同一规则锁定权重。')
        add()
    add('## 四份权重与两种决策方式')
    add()
    add('B 是未微调的底座。S 是标准后缀 SFT（β = 1），T 是树分解 Listwise（β = 0），H 是混合目标（β = 0.25）。G 直接贪心生成，P 对全部 77 条完整合法后缀打分。点击组名可查看原始 JSONL。')
    add()
    add('| 组别 | 正确数 | Accuracy ↑ | Macro-F1 ↑ | ECE ↓ | 平均 ms ↓ | P50 ms | P95 ms | 合法率 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in 'BSTH':
        for m in 'GP':
            name=a+'-'+m
            d=table[name]
            add(f"| [{name}](../../runs/{a}/{split}/{m}.jsonl) | {d['correct']}/{n} | {pct(d['accuracy'])} | {pct(d['macro_f1'])} | {pct(d['ece'])} | {d['latency_mean_ms']:.2f} | {d['p50_ms']:.2f} | {d['p95_ms']:.2f} | {pct(d['valid_rate'])} |")
    add()
    add('准确率将无效答案计错。Macro-F1 在官方 77 类上等权平均，无效预测只给真实类别计漏判。ECE 使用 15 个等宽桶，包含所有题，空桶跳过，最后一桶含 1。全部数值均未做温度校准。')
    add()
    add('![训练目标消融](figures/ablation.png)')
    add()
    add('## 逐题纠错与决策变化')
    add()
    add('A 为 G 无效而 P 正确，B 为 G 合法但错误而 P 正确，C 为 G 正确而 P 错误。R 沿每个节点概率最高的合法分支贪心选择，Q 对各节点的合法分支局部归一化，再比较整条路径。R、Q 均复用 P 计算的边概率。')
    add()
    add('| 权重 | A | B | C | 净增 A+B−C | R−G | P−R | G/P 分歧 | P/Q 分歧 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in 'BSTH':
        d=pairs[a]
        add(f"| {a} | {d['A']} | {d['B']} | {d['C']} | {d['net']:+d} | {d['r_minus_g']:+d} | {d['p_minus_r']:+d} | {pct(d['g_p_disagreement'])} | {pct(d['p_q_disagreement'])} |")
        assert d['net']==d['A']+d['B']-d['C']==d['r_minus_g']+d['p_minus_r'] and not d['g_r_violations']
    add()
    add('四份权重均满足两种分解恒等式。所有合法 G 都与 R 相同。R−G 是固定贪心搜索、加入合法性约束后的答对题数变化。P−R 是进一步比较完整路径后的变化。分解依赖切换顺序，不能据此断定模型内部是否已经理解意图。')
    add()
    add('![配对纠错分解](figures/decomposition.png)')
    add()
    add('## 合法概率与校准')
    add()
    add('G 的原生置信度是实际输出串的概率，P 使用所选类在 77 类中的归一化概率。主表 ECE 在同一决策方式内比较。下面额外固定 G 合法的样本子集，再分别从相同 P 分布中读出 G、P 各自选择的概率。后三列是所有题在真实答案路径上、各位置的合法 token 概率质量均值。')
    add()
    add('| 权重 | G 合法数 | G 合法子集准确率 | G 选项 ECE | P 选项 ECE | 首位合法质量 | 次位合法质量 | 右括号质量 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a in 'BSTH':
        p=pairs[a];d=p['common'];g=table[a+'-G']
        add(f"| {a} | {d['n']} | {pct(g['valid_accuracy'])} | {pct(d['G_ece_on_P'])} | {pct(d['P_ece_on_P'])} | "+' | '.join(pct(x,4) for x in p['mean_gold_m'])+' |')
    add()
    add('![预测可靠性](figures/reliability.png)')
    add()
    add('## 训练和测时')
    add()
    add('S、T、H 共享底座、LoRA 初始权重与数据顺序，每组 9,003 条、563 次更新，最后一批按 11 条归一。训练用 BF16，评测统一采用 FP32、关闭 TF32。直接用 BF16 对照 3 × 77 条路径时最大概率差为 0.07530，超过 0.005。改用 FP32 后为 0.00002158，三题首选均一致。该决定发生在验证和测试之前。')
    add()
    add('| 权重 | 更新数 | 训练计算分钟 | 训练峰值 MiB | G 平均步数 | P−G 平均耗时 ms |')
    add('|---|---:|---:|---:|---:|---:|')
    for a in 'BSTH':
        tr=load(f'runs/{a}/training.json') if a!='B' else None
        g,p=table[a+'-G'],table[a+'-P']
        val=f"{tr['updates']} | {tr['compute_s']/60:.2f} | {tr['peak_MiB']:.1f}" if tr else '0 | — | —'
        add(f"| {a} | {val} | {g['mean_steps']:.3f} | {p['latency_mean_ms']-g['latency_mean_ms']:+.2f} |")
    add()
    add('训练分钟为逐更新计算耗时之和，峰值为 PyTorch 已分配显存。逐题延迟在同一块 RTX 4070 Laptop 上测得，批量 1，适配器未合并。各行先预热 20 道训练题，再单独计时。时段包含套用模板、分词、传输、前缀和后缀计算、解析与结果回传，前后同步 CUDA。写盘与诊断另计。P 一次编码公共前缀，按 8 个首位子树打包，使用掩码隔离。单轮顺序测时仍可能受温度、功耗和后台负载影响。')
    add()
    if test:
        describe_runtime(add)
        add('![训练过程中的两项损失](figures/training.png)')
        add()
        describe_classes(add,stats)
        ov=stats['overlap_counts']
        add('## 数据重合与错例')
        add()
        add(f"小写并合并空白后，测试集有 {ov['selected']} 条与实际训练样本重合，{ov['validation']} 条与验证集重合。测试集内部有 {len(stats['test_duplicates'])} 组重复。所有统计保留官方 3,080 条口径。详见[重合清单](../../checks/test_data.json)。")
        if ov['selected']:
            add()
            add('其中，与实际训练样本重合部分的各行正确数为 '+ '、'.join(f"{k} {v}/{ov['selected']}" for k,v in stats['overlap_correct'].items())+'。')
        add()
        add('汇总计数后，按权重与情形分别选取相关预测置信度最高的两条，同分按样本 ID 排序。下表每种情形摘一例，依次优先取 H、T、S、底座。完整列表含原文、标签、输出及各自置信度。')
        add()
        cases=load('results/test/cases.json')
        kinds={'A_invalid_to_correct':'格式无效后改对','B_wrong_to_correct':'合法错答后改对','C_correct_to_wrong':'由对变错','high_confidence_P_error':'高置信误判','H_wins_vs_T':'H 对、T 错','H_loses_vs_T':'H 错、T 对'}
        add('| 情形 | 组与样本 ID | 客户原文 | 真值 | 对照输出 | P 预测与置信度 |')
        add('|---|---|---|---|---|---|')
        for kind,text in kinds.items():
            subset=[r for r in cases if r['category']==kind]
            if not subset:continue
            r=min(subset,key=lambda v:('HTSB'.index(v['arm']),-v['P_conf'],v['id']))
            other='T-P '+r['T_P'] if r['T_P'] else 'G '+(r['G'] if r['G']!='invalid' else repr(r['G_raw']))
            add(f"| {text} | {r['arm']} {r['id']} | {safe(r['text'])} | {r['truth']} | {safe(other)} | {r['P']} ({pct(r['P_conf'])}) |")
        add()
        add('固定编号与展示顺序使三组具有可比性，也限制了结论的范围。当前实验未测量候选重排、任务迁移或通用能力保留情况。β = 0.25 是预先选择的单一探测点。')
        add()
    add('## 复核文件')
    add()
    add('[逐题对照](per_item.csv) · [主表](metrics.csv) · [配对分解](decomposition.csv) · [置信度分桶](bins.csv) · [共同子集 ECE](common_ece.csv) · [分步合法概率](legal_mass.csv) · [逐类指标](class_metrics.csv) · [混淆计数](confusions.csv)')
    add()
    if test:
        add('[全部选例](cases.csv) · [配对区间](bootstrap.json) · [测试协议](../../locks/test_protocol.json) · [独立复算](../../checks/recompute_test.json) · [原始验证汇总](../validation/summary.json)')
    else:
        add('[训练锁定](../../locks/train_protocol.json) · [独立复算](../../checks/recompute_validation.json)')
    add()
    (ROOT/f'results/{split}/RESULTS.md').write_bytes(('\n'.join(out)).encode())
    print('written',split,len(out),'lines')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['validation','test'])
    write_note(ap.parse_args().split)
