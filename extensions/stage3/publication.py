"""Publish the completed 18 runs. Keep the edited prose in REPORT_DRAFT.md."""
from src.common import ROOT, read, write
from .sync import REPORT, inject
from .prepare import RUNS, HERE, CFG
from .plot import render
from .details import compute


def replace_block(path, start, end, text):
    source=path.read_text(encoding='utf8')
    assert source.count(start)==1
    i=source.index(start)
    j=source.index(end,i) if end else len(source)
    write(path, (source[:i]+text.strip()+'\n\n'+source[j:]).rstrip()+'\n')


def publish(label,s):
    groups,dirs,changes,old,flow=compute(s)
    render(s,groups,changes)
    means=s['means']
    arms=['T','HN_C','Random','Pair','Remap','PairRemap']
    rows={(r['arm'],r['seed']):r for r in s['rows']}
    contrasts={(r['contrast'],r['metric']):r for r in s['paired']}
    def ci(r):
        return f"{r['delta_pp']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
    def effect(contrast,metric):
        return ci(contrasts[contrast,metric])
    def value(a,k):
        return f'{means[a][k][0]:.2f}'
    def fmt(a,k):
        return f'{means[a][k][0]:.2f} ± {means[a][k][1]:.2f}'
    def change(name,k):
        return f"{contrasts[name,k]['delta_pp']:+.2f}"
    def pct(k):
        return f"{100*old[k]/old['n']:.2f}%"
    keys=('original','code','row','pair_error','macro_f1','ece')
    main=['| 训练组 | 原表 ↑ | 换号 ↑ | 换序 ↑ | 定向误判 ↓ | 宏 F1 ↑ | ECE ↓ |',
          '|---|---:|---:|---:|---:|---:|---:|']
    detail=['| 训练组 | 种子 | 原表 | 换号 | 换序 | 定向误判 | 宏 F1 | ECE |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        vals=[value(a,k) for k in keys]
        for j,k in enumerate(keys):
            optimum=(min if k in ('pair_error','ece') else max)(means[b][k][0] for b in arms)
            if vals[j]==f'{optimum:.2f}':
                vals[j]='**'+vals[j]+'**'
        main.append('| '+a+' | '+' | '.join(vals)+' |')
        for seed in CFG['seeds']:
            detail.append(f'| {a} | {seed} | '+' | '.join(f'{rows[a,seed][k]:.2f}' for k in keys)+' |')
    table='\n'.join(main)
    appendix='\n'.join(detail)
    counts=[sum((d['avoided']>0)-(d['avoided']<0)==k for d in dirs) for k in [1,0,-1]]
    g,h=groups
    escaped=flow['fixed']+flow['shifted']
    remaining=flow['retained']+flow['new']
    invalid={a:sum(3080-read(RUNS/f'{a}_s{seed}'/'eval/test/original/G/summary.json')['metrics']['valid']
                   for seed in CFG['seeds']) for a in arms}
    # These examples and claims in the edited abstract and commentary are run-specific.
    assert (counts,escaped,remaining,g['net_correct'],h['net_correct'])==([26,6,1],97,252,53,-79)
    assert all(r['delta_pp']>0 for r in changes) and len(changes)==18
    assert [change('Remap-T',k) for k in keys[:3]]==['-0.68','+33.56','+27.52']
    assert [value(a,'pair_error') for a in ('T','Pair')]==['8.38','6.36']
    assert all(rows['Pair',seed]['pair_error']<rows[a,seed]['pair_error']
               for a in ['T','Random','HN_C'] for seed in CFG['seeds'])
    report=REPORT/'REPORT_DRAFT.md'
    chapter=f"""## 6. 动态编号与混淆对感知训练

### 6.1 用同一批问题分离两种错误

用户说新卡一周多还没收到。把“新卡未送达”从 [12] 改成 [08]，正确的语义判断应保持不变，输出却必须随之改变。另一类错误发生在编号完全不变时，例如把“无法通过身份验证”判成“如何验证身份”。我们分别用 Remap 和 Pair 干预这两个环节，再用 PairRemap 检验二者能否叠加。

![方法图 C　Remap 改变编号与意图的对应关系，Pair 改变训练时比较的路径](figures/method_stage3.png)

**控制条件。** 六组各训练三个种子（42、43、44），每个种子内共享 LoRA 初始化和样本顺序。每组一轮 9,003 条、563 步。T 是同期树损失基线，HN_C 对原 15 个困难类加倍赋权并归一化，Random 用于控制增加负类损失的影响。第 5.5 节 T 的历史均值为 80.13%，本轮重训为 {fmt('T','original')}%。下文差值均在本轮内配对。

**评测口径。** 原表在验证集和测试集均测 G 与 P。测试时另设三套只换编号、三套只换行序的提示，仅测 P。用逆映射把预测和概率分布还原到 77 个语义类别。每个种子先平均同类的三套置换，再对种子等权平均。

{label} 合计 479,520 条记录，测试集始终只有 3,080 题，每类 40 题。差值单位为百分点，按未舍入值计算。方括号给出按类别分层、以题为单位的 10,000 次配对 Bootstrap 95% 区间，同一题的各组、种子与置换同时重采样。区间以已训练模型和给定置换为条件。

### 6.2 Remap 让模型跟随当前编号表

**训练操作。** 每个种子按类别分层抽取 4,502 条样本，逐题独立置换 77 个编号，意图名称和行序保持不变。提示中的编号与监督后缀使用同一张表，其余 4,501 条仍使用原表。这样，同一意图可以对应不同的输出路径。训练总量和测试时的候选打分算法保持不变。

![图 9　Remap 与同期 T 的语义准确率及每个种子、每套置换下的配对增益](figures/stage3_results.png)

**同题复核。** 测试题 test:00001 的原文为“I still have not received my new card, I ordered over a week ago.”。在原表上，两个方法的三个种子均答对。下表列出种子 42 的输出。

| 提示表 | 正确编号 | T 输出 | T 对应意图 | Remap 输出 |
|---|---:|---:|---|---:|
| 原表 | 12 | 12 | 新卡未送达 | 12 |
| 换号 1 | 08 | 18 | 预计送达时间 | 08 |
| 换号 2 | 30 | 31 | 卡片无法使用 | 30 |
| 换号 3 | 46 | 40 | 预计送达时间 | 46 |

三个种子合计九次换号，T 均答错，Remap 均答对。这是事后选取的案例，整体效果看图 9。

**换号是直接检验。** T 从原表的 {value('T','original')}% 降至 {value('T','code')}%，Remap 从 {value('Remap','original')}% 降至 {value('Remap','code')}%。换号损失由 {value('T','code_drop')} 缩至 {value('Remap','code_drop')} 个百分点。Remap 在换号条件下领先 **{effect('Remap-T','code')}**，原表差值为 {effect('Remap-T','original')}。原表精度有小幅代价。

**换序检验迁移。** 训练从未打乱行序，仅移动意图所在行时，准确率仍从 {value('T','row')}% 提高到 {value('Remap','row')}%，差值为 **{effect('Remap-T','row')}**。18 个组合全部改善，最小增益为 {min(r['delta_pp'] for r in changes):.2f} 个百分点。换序后仍比原表低 {value('Remap','row_drop')} 个百分点，表明行位置依赖尚未消除。

**预测是否稳定？** 同题扰动前后预测同一意图的比例，换号从 {value('T','code_agreement')}% 升至 {value('Remap','code_agreement')}%，换序从 {value('T','row_agreement')}% 升至 {value('Remap','row_agreement')}%。一致也可能是两次都答错。进一步只看原表两组都答对且正确编号确实改变的 {old['n']:,} 次配对观测，T 和 Remap 的答对率分别为 {pct('T_correct')} 和 {pct('Remap_correct')}，直接输出旧编号的比例仅为 {pct('T_old')} 和 {pct('Remap_old')}。因此，照抄旧编号只能解释少量失败。结果支持模型对提示表变化更稳健，尚不能据此断言内部形成了特定的语义匹配机制。

### 6.3 Pair 减少了哪些错误

**给每个源类指定竞争意图。** 在前期 T 的 1,000 条验证记录中，对每个真实类别选误判最多且出现至少两次的竞争类，并列取较小标签 ID。得到 33 个有向对，覆盖 4,159 条训练样本。其中 14 个源类也属于原 15 个困难类。Random 在同一批样本上按源类随机指定非真值类，单独检验选谁做负类的作用。

**路径间隔。** 在树损失上叠加 0.5 × softplus(1 + 负类得分 − 正类得分)。两项得分都取两位数字和右括号的全词表对数概率之和，并共同反向传播。未覆盖样本只用树损失。定向误判率的分母是 33 个源类的 1,320 题，分子只计误判为指定竞争类的题目。

![图 10　原表上的定向误判率及分组准确率变化，右图横线为配对 95% 区间](figures/stage3_pair.png)

**选择竞争者确有作用。** Pair 的定向误判率为 {value('Pair','pair_error')}%，相对 T 的差值为 {effect('Pair-T','pair_error')}，相对降幅为 {100*(1-remaining/flow['target_errors']):.1f}%。相对 Random 和 HN_C 的差值分别为 {effect('Pair-Random','pair_error')}、{effect('Pair-HN_C','pair_error')}，三个种子方向一致。33 对中 {counts[0]} 对下降、{counts[1]} 对不变、{counts[2]} 对增加。

**错误去向。** 三个种子累计，T 的 {flow['target_errors']} 次定向误判中，{flow['retained']} 次保留，{flow['fixed']} 次改对，{flow['shifted']} 次转为其他错误。脱离原错误方向的 {escaped} 次中有 {100*flow['fixed']/escaped:.1f}% 改对。另有 {flow['new']} 次新增，最终为 {remaining} 次。“无法通过身份验证 → 如何验证身份”从 21 次降至 14 次，“取现金额有误 → 不认识这笔取款”从 14 次降至 8 次。

**整体收益受限。** 目标类准确率从 {g['T']:.2f}% 升到 {g['Pair']:.2f}%，差值 {ci(g)}，累计多答对 53 次。其余 44 类从 {h['T']:.2f}% 降到 {h['Pair']:.2f}%，差值 {ci(h)}，累计少答对 79 次。全体净少 26 次，差值 {effect('Pair-T','original')}，区间跨零。若优先考虑原 15 个困难类，HN_C 的 {value('HN_C','hard')}% 仍高于 Pair 的 {value('Pair','hard')}%。

### 6.4 六组对照与联合训练的交互

**PairRemap** 先在语义空间选定竞争者，再用同一次置换更新提示、正确路径和竞争路径。下表为三种子均值（%）。定向误判、宏 F1 和 ECE 均在原表评测，粗体标出各列最优值，逐次结果见附录。

{table}

![图 11　三种干预相对 T 的变化。各列横轴范围不同，虚线为零差值](figures/stage3_joint.png)

**联合目标能否兼得？** 联合组相对 T 的换号、换序准确率分别变化 {change('Joint-T','code')}、{change('Joint-T','row')}，定向误判率变化 {change('Joint-T','pair_error')}，但原表准确率变化 {effect('Joint-T','original')}。相比 Remap，联合组的定向误判率下降 {abs(contrasts['Joint-Remap','pair_error']['delta_pp']):.2f} 个百分点，换号准确率也降低 {abs(contrasts['Joint-Remap','code']['delta_pp']):.2f} 个百分点。相比 Pair，定向误判率又高出 {contrasts['Joint-Pair','pair_error']['delta_pp']:.2f} 个百分点。

**检验可加性。** 用（联合组 − Remap）−（Pair − T）衡量加入 Pair 的效果是否随编号策略而改变。换号交互为 {effect('interaction','code')}，换序为 {effect('interaction','row')}。两者均低于简单相加的预期。原表准确率和定向误判率的交互分别为 {effect('interaction','original')} 和 {effect('interaction','pair_error')}，区间均跨零。这里观察到的是输出层面的交互，尚未直接测量梯度冲突。

**方法选择。** 编号或列表会变化时优先选 Remap。若特定误判代价高，优先比较 Pair 与现有方案的实际错误成本。两种约束并存时，联合组提供折中。固定原表上 Random 的均值最高，但与 Pair 的差异区间跨零，不能据此确认其普遍占优。

---"""
    heading='## 6. 动态编号' if '## 6. 动态编号' in report.read_text(encoding='utf8') else '## 6. Stage-3'
    replace_block(report,heading,'## 7. 局限性',chapter)
    replace_block(report,'### 附录 A', '### 附录：小组成员',f"""### 附录 A　第三阶段 18 次训练的测试结果

每行对应一次独立训练的末轮检查点，全部使用 P，单位为百分比。每个换号或换序值已经平均三套置换。宏 F1 和 ECE 基于原表，定向误判率越低越好。

{appendix}

**种子波动。** 换号准确率的均值与样本标准差分别为 T {fmt('T','code')}%、Remap {fmt('Remap','code')}%。换序分别为 {fmt('T','row')}% 和 {fmt('Remap','row')}%。定向误判率分别为 T {fmt('T','pair_error')}%、Pair {fmt('Pair','pair_error')}%。这些标准差衡量三次训练间的波动，与第 6 章的题目抽样区间含义不同。

**生成合法性。** 每组原表 G 共 9,240 次测试预测。Remap 与 PairRemap 分别出现 {invalid['Remap']} 和 {invalid['PairRemap']} 次非法输出，其余四组均为零。P 在合法候选中选择，本文的鲁棒性结论限定于 P。

**复核路径。** 在 extensions/stage3/results/ 下，per_seed.csv 保留逐次指标，metrics.csv 保留各置换结果和评测后端，contrasts.csv 保留区间。diagnostics/ 下的 perturbations、old_code、directions、subgroups 四张 CSV 对应图 9 的增益、旧编号检验、逐对流向和分组得失。case_00001.csv 记录示例的逐次输出。""")
    lead=f"""**Remap 提高了更换编号表后的判断准确率。** 相对本轮 T，换号准确率从 41.09% 升至 74.65%（+33.56 个百分点），换序从 37.50% 升至 65.02%（+27.52 个百分点）。只训练换号，18 个种子与置换组合均有改善。原表从 79.91% 降至 79.23%。

**Pair 减少指定方向的误判。** 33 个源类的定向误判率从 8.38% 降到 6.36%。目标类累计多答对 53 次，其余类少答对 79 次。PairRemap 兼顾两项指标，但两种扰动下的收益都低于简单相加的预期。"""
    brief=f"""{label} 六种方法 × 三个种子，测试集始终为 3,080 题。下表为 P 的三种子均值（%），定向误判只统计原表的 1,320 道目标类题目。"""
    guide='[报告第 6 章与附录](report/REPORT_DRAFT.md) · [实验协议](extensions/stage3/README.md) · [方法图](report/figures/method_stage3.png) · [Pair 分析](report/figures/stage3_pair.png) · [联合对照](report/figures/stage3_joint.png) · [逐种子表](extensions/stage3/results/per_seed.csv) · [配对区间](extensions/stage3/results/contrasts.csv)'
    inject(ROOT/'README.md','##',lead+'\n\n![Remap 的逐种子增益](report/figures/stage3_results.png)\n\n'+brief+'\n\n'+table+'\n\n'+guide,'## 本次结果与报告入口')
    inject(ROOT/'EXPERIMENT_TRACKER.md','##',brief+'\n\n'+table+'\n\n'+lead+'\n\n'+guide)
    inject(HERE/'README.md','##',lead+'\n\n'+brief+'\n\n'+table+"""

**复算入口**　[逐种子结果](results/per_seed.csv) · [区间](results/contrasts.csv) · [错误流向](results/target_transitions.csv) · [分组准确率](results/diagnostics/subgroups.csv) · [33 对明细](results/diagnostics/directions.csv) · [逐置换增益](results/diagnostics/perturbations.csv) · [旧编号检验](results/diagnostics/old_code.csv) · [新卡未送达案例](results/diagnostics/case_00001.csv)

sync 从已校验的逐题预测生成 diagnostics 下的五张表。旧编号统计只保留 T、Remap 原表均正确且真值编号改变的观测，按同一题、种子、置换比较。用语义预测查当次编号表，再与原真值编号比较。三种子和三套置换累计 20,467 次观测，不能视作独立问题。

按 metrics.csv，180 个评测条件中有 58 个使用通过跨卡核验的结果，122 个使用批量后端。跨卡抽检最大绝对概率差约 0.0000413，低于 0.0001。前文的辅助评测分工表示调度安排，最终采用情况以逐条件记录为准。""")
    inject(REPORT/'VIDEO_SCRIPT.md','##',label+'\n\n'+lead+'\n\n提醒听众，图 9 的 18 格来自两个方法在三个种子、六套置换上的比较。训练总数另按六种方法乘三个种子计算。')
