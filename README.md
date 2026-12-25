# BANKING77 组员下载指南

[下载完整实验包 v1.0.0](https://github.com/colinhe20-oss/BANKING77-NLP-Project/releases/tag/v1.0.0) · [报告](report/NLP_Project_Report.docx) · [报告源稿](report/REPORT_DRAFT.md)

本分支供浏览代码、报告和结果。完整复现请下载 Release 的三个分卷，放在同一目录，用 7-Zip 打开 BANKING77.zip.001 并解压。先读「组员必读.md」。GitHub 自动生成的 Source code 不含基础权重、适配器和大批量逐题记录。ARTIFACTS.sha256 对应完整解压后的 Final Project，校验请在该目录执行。

---

# 面向大语言模型结构化决策的训练目标、概率归一化与后训练优化研究

本项目执行浙江大学 NLP 课程选题三。原始课程选题与评分要求见 [2026fall大作业选题及要求/](2026fall大作业选题及要求/)。[进度与结果表](EXPERIMENT_TRACKER.md) 由实际文件生成。原样保存的[交接说明](protocol/START_HERE.md)沿用旧目录结构，项目内可直接打开[实验方案](protocol/EXPERIMENT_PLAN.md)和[原任务表](protocol/EXPERIMENT_TRACKER.md)。

## Stage-3 · 混淆对与编号鲁棒性

**Remap 提高了更换编号表后的判断准确率。** 相对本轮 T，换号准确率从 41.09% 升至 74.65%（+33.56 个百分点），换序从 37.50% 升至 65.02%（+27.52 个百分点）。只训练换号，18 个种子与置换组合均有改善。原表从 79.91% 降至 79.23%。

**Pair 减少指定方向的误判。** 33 个源类的定向误判率从 8.38% 降到 6.36%。目标类累计多答对 53 次，其余类少答对 79 次。PairRemap 兼顾两项指标，但两种扰动下的收益都低于简单相加的预期。

![Remap 的逐种子增益](report/figures/stage3_results.png)

已复算。正式训练 18/18，验证预测 36,000/36,000，测试预测 443,520/443,520。 六种方法 × 三个种子，测试集始终为 3,080 题。下表为 P 的三种子均值（%），定向误判只统计原表的 1,320 道目标类题目。

| 训练组 | 原表 ↑ | 换号 ↑ | 换序 ↑ | 定向误判 ↓ | 宏 F1 ↑ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| T | 79.91 | 41.09 | 37.50 | 8.38 | 79.72 | 1.98 |
| HN_C | 78.84 | 39.56 | 35.88 | 7.68 | 78.66 | 2.10 |
| Random | **79.98** | 40.60 | 37.54 | 8.51 | **79.77** | **1.87** |
| Pair | 79.63 | 41.72 | 38.11 | **6.36** | 79.36 | 2.09 |
| Remap | 79.23 | **74.65** | **65.02** | 8.91 | 78.49 | 2.12 |
| PairRemap | 78.80 | 73.52 | 64.56 | 7.42 | 78.12 | 1.98 |

[报告第 6 章与附录](report/REPORT_DRAFT.md) · [实验协议](extensions/stage3/README.md) · [方法图](report/figures/method_stage3.png) · [Pair 分析](report/figures/stage3_pair.png) · [联合对照](report/figures/stage3_joint.png) · [逐种子表](extensions/stage3/results/per_seed.csv) · [配对区间](extensions/stage3/results/contrasts.csv)

## 本次结果与报告入口

- **最终报告与展示**：[报告 Markdown 源稿](report/REPORT_DRAFT.md) · [Word 版报告](report/NLP_Project_Report.docx) · [纯文字版报告](report/NLP_Project_Report.txt) · [展示录屏脚本](report/VIDEO_SCRIPT.md)
- **Stage-1 主实验产物**：[结论与案例](results/test/FINDINGS.md) · [八组测试主表和图](results/test/RESULTS.md) · [逐题对照 CSV](results/test/per_item.csv) · [验证记录](results/validation/RESULTS.md) · [复算结果](checks/recompute_test.json)
- **Stage-1 实验复核**：[审计报告](checks/audit/EXPERIMENT_AUDIT.md) · [审查清单和哈希](checks/audit/EXPERIMENT_AUDIT.json)
- **Stage-2 扩展实验产物**：[扩展汇总 JSON](extensions/results/summary.json) · [扩展汇总 CSV](extensions/results/summary.csv) · [温度缩放](extensions/results/calibration.json) · [全测试集逆 KL 校验](extensions/results/kl_full_test/verification.json) · [BoolQ 底座全量复核](extensions/results/boolq_B_recheck.json)

前两阶段保留原评测口径，第三阶段以同期重训的 T 为基线。
- **Stage-1 主比较（BANKING77 官方测试集 3,080 题，种子 42）**：T-P 答对 2,459 题（**79.84%**），H-P 和 S-P 各答对 2,445 题（79.38%）。H-P 相对 T-P 的准确率差为 −0.455 个百分点（95% 配对区间 [−1.104, +0.195] 个百分点）。三组微调模型的贪心生成全部合法，切到完整候选打分 P 后分别净增 15、13、5 题；H-P 的未校准 ECE 最低（1.62%）。
- **Stage-2 多种子稳定性（Seed 42 / 43 / 44）**：三组微调目标均值相差不到 0.19 个百分点，其中 **T-P 平均准确率为 80.13 ± 0.26%**（波动最小），H-P 为 80.01 ± 0.65%，S-P 为 79.95 ± 0.55%。
- **Stage-2 逆 KL 锚定与全量漂移审计（9 组 × 3,080 题 = 27,720 条记录）**：λ 从 0 增至 0.50 时，全测试集平均逆 KL 从 **5.0071 降至 2.2077 nats/题**，主任务准确率从 79.84% 降至 59.32%，BoolQ 语义 AUROC 从 79.31% 降至 76.89%；轻度正则（λ = 0.05）仅比 T 多答对 1 题（+0.032 pp，区间跨零）。
- **Stage-2 困难负例、温度校准与 BoolQ 迁移（1,000 题）**：验证集混淆类加权 `HN_C` 在 15 个困难类上多答对 45 题（+7.50 pp），其余 62 类少答对 94 题（−3.79 pp）；在线软间隔 `HN_M` 取得最低原始 ECE（1.26%）。温度缩放将底座 `B` 的 ECE 从 38.02% 降至 5.03%（T* = 3.581），三个种子的 S、T、H 温度接近 1（T* ∈ [0.970, 1.012]）。BoolQ 同时改变提示措辞和答案形式后，自然 `Yes/No` 语义 AUROC 从底座 75.33% 提升至 `T` 的 **79.31%**。

## 实验问题

第三阶段检验两个问题。编号和行序如何影响模型判断？针对竞争意图的排序训练能纠正多少错误，又会给其他类别带来什么代价？

同一模型用全词表贪心生成 G 或完整候选打分 P 时，分类表现如何变化？把正确路径上的合法概率质量加入训练目标，能否改善 P 的分类或 G 的输出合法性？

| 权重 | 训练目标 | 可复用产物 |
|---|---|---|
| B | 官方 Qwen3-0.6B，冻结 | [底座版本与校验值](configs/sources.json) |
| S | 后缀 SFT，β = 1 | [S 适配器](runs/S/adapter/) |
| T | 树分解 Listwise，β = 0 | [T 适配器](runs/T/adapter/) |
| H | 树分解加部分合法质量惩罚，β = 0.25 | [H 适配器](runs/H/adapter/) |

预先指定的主比较为 H-P 与 T-P 的准确率差。S-P 是必报基线。三组只切换 β，各自加载[同一个初始化](initial/)，沿同一顺序训练 9,003 条、1 轮、563 步，末批按实际的 11 条求均值。三组均只训练 28 层的 q_proj 与 v_proj LoRA，共 1,146,880 个可训练参数。固定种子 42，数据划分种子 2026。

## 如何理解 β

在正确编号的每个前缀上，令 pₜ 为下一 token 的全词表概率，mₜ 为其分配给所有合法下一 token 的概率之和，yₜ 为正确 token。下面三项都对真实后缀的位置求和。左方括号已在提示里，右方括号受监督，提示和 EOS 不计入损失。

    L_tree  = −Σₜ log(pₜ(yₜ) / mₜ)
    L_legal = −Σₜ log(mₜ)
    L(β)    = L_tree + β L_legal = (1 − β) L_tree + β L_SFT

例如编号 12 的最后一步只有右方括号合法。树损失在这一步恒为零，合法项仍会惩罚模型把概率分给其他 token。训练阶段只需正确路径上的三处词表分数。推理阶段 P 则比较所有完整后缀，包括每条路径最后的右方括号。这里没有冻结参考模型的 KL 项。

| 训练前检查 | 证据 |
|---|---|
| 10,003 条训练池按规范化文本分组，训练与验证同文交集为空，核验分词边界与长度 | [划分与编码](checks/R01.json) |
| 三类手算例的 P 选 10，Q 和 R 选 02。β = 1 与独立交叉熵的损失差 7.63×10⁻⁶、最大 logit 梯度差 1.06×10⁻¹⁰ | [概率与梯度](checks/R02.json) |
| 小型 Qwen3 上 3 个监督位置与完整教师强制的 LoRA 梯度最大差 1.35×10⁻⁷ 以内 | [教师强制](checks/teacher_forcing.json) |
| 无效、缺失、重复、空桶与配对分解 | [合成数据测试](checks/R03.json) |
| S 以 G 判定，T 以 Q 判定。40 步后都从 3/8 提高到 8/8，保存与重载结果一致 | [S 记忆检查](checks/memory/S/summary.json)、[T 记忆检查](checks/memory/T/summary.json) |

## 运行决策

- 两台校内服务器在预检时均有作业占卡。[node04 记录](logs/school/prelock_gpu.txt) 和 `logs/cv_probe_*.txt` 保存当时的读数。正式运行使用已接通电源的 RTX 4070 Laptop 8 GB，训练采用 BF16、微批量 1、梯度累积 16、非重入梯度检查点。
- 在相同的三条训练问题上，默认 BF16 下分块缓存与朴素教师强制的最大候选概率差为 0.07530，超过 0.005 的验收线。将推理统一为 FP32、关闭 TF32 后，最大差约 0.00002158，三题首选均相同。这项选择在验证与测试之前完成。详见 [BF16](checks/R04_bfloat16.json)、[FP32](checks/R04_float32.json) 和 [附加数值排查](checks/diagnostics/)。
- [测速](checks/R06.json) 按三种训练中最慢的均值和 128 道训练题的同步耗时估算。按 6 小时净窗口计算，完整规模含 25% 余量约需 4.20 小时。这是预算，实测耗时见每个目录中的完成记录。
- 验证和测试逐题独立执行，G 和 P 都重新应用模板、分词、传输并计算前缀。预热是每行固定 20 道训练题。批量为 1，LoRA 不合并。诊断计算、日志和写盘不计入单题延迟。

## 代码与证据

| 内容 | 文件 |
|---|---|
| 官方模型与数据版本 | [sources.json](configs/sources.json)、[下载与内容校验](scripts/fetch.py) |
| 样本、划分、编号与提示 | [data.py](src/data.py)、[编号表](data/mapping.json)、[完整输入](data/example_prompt.txt)、[分词](data/tokens.json) |
| 训练损失、推理和指标 | [tree.py](src/tree.py)、[infer.py](src/infer.py)、[metrics.py](src/metrics.py) |
| 训练与试验 | [training.py](src/training.py)、[pilot.py](src/pilot.py)、[测试用例](tests/) |
| 正式运行 | [参数](configs/experiment.json)、[锁定实现](src/protocol.py)、[评测入口](src/evaluation.py) |
| 训练锁定 | [协议及文件哈希](locks/train_protocol.json)、[本机环境](checks/environment_speed.json) |
| 逐题结果 | `runs/{B,S,T,H}/{validation,test}/{G,P}.jsonl`，每个文件的统计单位均为问题 |
| 训练过程 | `runs/{S,T,H}/updates.jsonl`、`training.json`、`resume.pt`、`adapter/` |
| 独立复算 | [independent.py](analysis/independent.py) 使用原始 Parquet、NumPy、scikit-learn 和原始边概率，独立于训练与评测包 |
| 图与表 | `results/validation/`、`results/test/`、`extensions/results/figures/` 与 `report/figures/`，命名、分母和计量单位严格区分 |
| Stage-2 扩展 | [配置](extensions/config.json)、[扩展损失](extensions/losses.py)、[扩展训练](extensions/train.py)、[扩展评测](extensions/eval.py)、[语义 BoolQ](extensions/eval_boolq_semantic.py)、[全量 KL](extensions/full_kl.py)、[温度缩放](extensions/calibrate.py)、[汇总](extensions/analyze.py) |
| 报告与导出 | [报告源稿](report/REPORT_DRAFT.md)、[方法图生成](report/build_method_figures.py)、[Word/TXT 构建](report/build_docx.py)、[录屏脚本](report/VIDEO_SCRIPT.md) |
| 重启依据 | [启动日志与进程号](logs/)、[状态查看](analysis/status.py)、[进度生成](analysis/tracker.py) |

## 复核已完成的实验

本轮 18 次训练的[逐次结果](extensions/stage3/results/per_seed.csv)、[逐题诊断](extensions/stage3/results/diagnostics/)与[汇总](extensions/stage3/results/summary.json)已归档。运行 `.\.venv\Scripts\python.exe -B -m extensions.stage3.verify --final` 可只读检查第三阶段协议、预测哈希、导出内容和图件。需要重新生成第 6 章、附录 A 和图表时，使用 [Stage-3 同步步骤](extensions/stage3/README.md)。

在本机原项目下运行 `.\.venv\Scripts\python.exe -B -m analysis.verify_delivery --check` 可只读检查课程原件、三份协议、Stage-1 与 Stage-2 全部结果汇总、全测试集逆 KL 校验、全部图表、报告导出及 SHA-256 清单。无需 GPU 或联网。

若只查看实测结果与报告，优先打开 [report/NLP_Project_Report.docx](report/NLP_Project_Report.docx)（或 [report/REPORT_DRAFT.md](report/REPORT_DRAFT.md)）、[结果解读](results/test/FINDINGS.md)、[Stage-1 主表](results/test/RESULTS.md) 和 [Stage-2 扩展汇总](extensions/results/summary.json)。第三阶段已复算。正式提交前还需在报告附录填写五人姓名、学号与贡献占比（合计 100%）、补充 `成员信息.txt` 并完成 ≤10 分钟展示录屏。

## 从零执行

在单独的干净目录中复制 src、tests、scripts、configs、analysis、protocol 和依赖清单。不要在已有结果目录里重建锁文件。建议使用独立 Python 3.11 至 3.13 环境，向进程暴露单张支持 BF16 的 NVIDIA GPU。实跑环境使用 Python 3.13 和 CUDA 12.8 版 PyTorch 2.11。直接依赖见 [requirements.txt](requirements.txt)，本次主要包的实际版本见 [requirements-run.txt](requirements-run.txt)。本机与远端分别使用项目虚拟环境，只读复用已有 PyTorch。Windows 安装依赖遵循工作区的 Invoke-CodexPip.ps1 和临时目录预检规则，Linux 安装入口为 [setup_linux.py](scripts/setup_linux.py)。绘图需要微软雅黑、思源黑体等受支持的中文字体。

在项目根目录运行命令。下文的 `python` 表示激活该项目环境后的解释器，Windows 可直接使用 `.\.venv\Scripts\python.exe`。请保留 Python 的断言检查。模型访问只依赖已下载的官方文件，所有实际前向均以本地文件加载。

```powershell
python -c "from pathlib import Path; Path('runs').mkdir(); Path('logs').mkdir()"
python scripts/fetch.py train tokenizer model
python -m src.data train
python -m tests.checks
python -m tests.teacher
python -m tests.cache tiny
python -m tests.cache real --dtype float32
python -m src.pilot all
python -m src.protocol train --hours 6
python -m src.evaluation validation
python -m analysis.checkpoint S T H
python -m analysis.independent validation
python -m analysis.aggregate validation
python -m analysis.figures validation
python -m analysis.report validation
```

验证入口依次完成底座验证及三次独立训练、各自的末轮重载与验证。上面的 6 小时是本次预算，复现时要确认测速选择了 9,003 条。配套复核脚本按本次全量配置核对 563 次更新。先核实四份权重、三份训练清单、八行验证记录和数值检查。测试协议只在这些检查通过后生成。下载脚本将测试文件与训练文件分开。以下步骤读取官方测试集，执行一次最终评测。

```powershell
python -m analysis.seal
python -m src.protocol test
python scripts/fetch.py test
python -m src.data test
python -m src.evaluation test
python -m analysis.independent test
python -m analysis.aggregate test
python -m analysis.figures test
python -m analysis.report test
python -m analysis.tracker
```

完成 Stage-1 后，运行以下命令可在不修改任何 Stage-1 封存文件的前提下复现 Stage-2 扩展实验（多种子、KL 正则、困难负例、温度校准、双版本 BoolQ 与全测试集逆 KL）及最终 Word / 纯文本报告（导出 `.docx` 需额外安装 `python-docx`、`lxml` 且 `pandoc` 在 `PATH` 中）：

```powershell
python -m extensions.tests
python -m extensions.fetch_boolq
python -m extensions.prepare_seeds --device cuda
python -m extensions.train S_s43 T_s43 H_s43 S_s44 T_s44 H_s44 KL005 KL020 KL050 HN_M HN_F HN_C --micro 4
python -m extensions.eval B S_s42 T_s42 H_s42 S_s43 T_s43 H_s43 S_s44 T_s44 H_s44 KL005 KL020 KL050 HN_M HN_F HN_C --splits boolq
python -m extensions.eval S_s43 T_s43 H_s43 S_s44 T_s44 H_s44 KL005 KL020 KL050 HN_M HN_F HN_C --splits validation test --no-kl
python -m extensions.eval_boolq_semantic B S_s42 T_s42 H_s42 KL005 KL020 KL050 HN_M HN_F HN_C
python -m extensions.full_kl --batch-size 4
python -m extensions.calibrate
python -m extensions.analyze --sync-full-kl
python -m extensions.plot_stage2
python report/build_method_figures.py
python report/build_docx.py
python -m analysis.tracker
```

Stage-1 正式运行先检查 `python -m analysis.status` 和日志中的进程号，确认没有同一任务仍在运行。若中断，使用原目录和同一个阶段的命令。Stage-1 训练每 25 步及最后一步原子保存适配器、优化器、随机状态和已完成的日志。重启验证协议、设备、初始权重和顺序，旧日志另存。逐题评测按原始顺序恢复，保留所有完整行并重新预热，禁止以结果优劣决定重试。下载或训练过程中不要替换已经锁定的文件。

## 逐题格式与解释

- `id` 由官方划分与零基行号组成。验证样本仍使用训练池的行号。`label_id` 与 `pred` 是零基类别，显示时加一并补零，无效预测记为 −1。每个 JSONL 同目录下的 `*.protocol.json` 记录权重与计时方法。
- G 保留原始后缀、每一步 token、全词表对数概率和停止原因。置信度为实际输出整串概率。只接受 `01]` 至 `77]`，无效输出按错答进入全部样本的 Accuracy、Macro-F1 和 ECE。
- P 保存 77 个全词表整串对数分数及其在候选集合上归一化后的分布。Q 先对每个节点的合法子项归一化。R 每个节点只选当前最高分的合法子项。三者都能从记录中的 162 个合法边对数概率复核，其顺序为首位 8 条、次位 77 条和右括号 77 条。局部归一化可能改变最终排序。
- G、P 主表 ECE 的置信度定义不同。另在同一套权重的 G 合法子集上，对 G 与 P 各自所选项读取同一个 P 分布，报告共同口径的 ECE。错误分解和置信区间均按同一批问题 ID 配对。
- Stage-1 主实验锁定单一种子（42）与固定两位补零编号；Stage-2 在 `extensions/` 中进一步覆盖了种子 43/44、冻结底座逆 KL 正则、三种困难负例策略、验证集温度缩放以及 BoolQ 双提示跨任务迁移。Stage-3 在同一任务上增加动态编号训练、换号和换序评测，以及有向混淆对的误判分析。结论限定于 `Qwen3-0.6B`、单轮微调预算与已测映射和行序。
