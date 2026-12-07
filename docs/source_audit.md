# 半导体符号回归项目：第一阶段文件清单与版本核对

## 结论

- 原始数据的主目录是 `/Users/gxs/Desktop/未命名文件夹/BNU_SOI`。排除文件名带“副本”的重复数据后，共 **127** 个唯一 CSV：DP 15、DN 13、PXB 49、PXP 49、ONE 1。另有 **1** 个内容重复的 DP 副本文件。
- 当前相关目录中 **没有发现 Jupyter Notebook（.ipynb）**。因此“Notebook”一项的记录为空，而不是遗漏。
- 中期报告以 **V2** 为止，不能代表当前项目的全部进展。当前实验目录另有 V3、V4、V5 和 WNMF 结果。
- 原始资料目录没有 Git 仓库；代码包有两个近重复目录，原始数据和报告分散在桌面与不同 Codex 任务目录。现已另行建立干净的本地私有仓库，原目录保持不变。
- 原始项目文件本次仅做只读扫描，没有移动、重命名、删除或覆盖。
- 完整逐文件说明见 `01_项目文件总清单.csv`。完全相同的文件及其替代路径见 `02_重复文件清单.csv`。

## 建议采用的资料优先级

| 优先级 | 资料 | 用途 |
|---|---|---|
| 1 | `/Users/gxs/Desktop/未命名文件夹/BNU_SOI` 中排除“副本”的原始 CSV | 原始输入数据 |
| 2 | `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/PhySINDy_代码包` 与 `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs` 中的 V3/V4/V5 代码 | 当前方法与实验实现 |
| 3 | `/Users/gxs/Documents/Codex/2026-10-04/yo/work/physindy_v3_results.csv`、`physindy_v4_results.csv`、`physindy_v5_law.csv` | 当前直接结果表 |
| 4 | `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/PhySINDy_研究笔记.md`、`基于符号回归的半导体掺杂浓度建模_研究报告.md` | 当前扩展研究和结果解释 |
| 5 | `/Users/gxs/Documents/Codex/2026-11-20/1/outputs/项目中期学术报告_附件7格式校对版_作者信息更新.docx` 或 `/Users/gxs/Documents/Codex/2026-11-19/11/outputs/项目中期学术报告_按附件7逐项校对版.docx` | 中期报告中的已确认叙述、V2 方法和结果 |
| 6 | 传统 SINDy 基线与桌面早期脚本 | V1 的正式方法；其他早期脚本用于追溯探索过程 |

## 文件分组

| 分组 | 作用 | 当前判断 |
|---|---|---|
| V1 `traditional_sindy.py` 与三档结果表 | 传统 SINDy 多项式/初等函数库基线 | 用户已明确确认 V1 是传统 SINDy |
| 探索分支 `/Users/gxs/Desktop/未命名文件夹/improved_sindy.py` | 物理函数库、峰区加权、Divide-and-Reduce、Gaussian gate、批次搜索与消融 | 真实实验分支，但不属于正式 V1～V5 编号 |
| V2 `/Users/gxs/Desktop/未命名文件夹/physindy_peakmape.py` | 保号对数、可平移/缩放核、变量投影、加权 STLSQ、Peak/Valley 指标 | 文件头明确写为 v2 |
| V3 `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/physindy_v3.py` | 修复 V2 的共线、阈值尺度、外层不连续和随机性问题 | 文件头有明确的“病因—处方”记录 |
| V4 `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/physindy_v4.py` | 用“物理剖面的对数”重构对数域函数库 | 文件头明确写为 v4；当前结果表 8 个 DP 算例 |
| V5 `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/physindy_v5_law.py` | 从逐份拟合转向族内平移律、母曲线和扩散长度分析 | 文件头明确写为 v5 |
| WNMF `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs/PhySINDy_代码包/01_主实验/nmf.py` | 用加权非负矩阵分解处理 PXB/PXP 多区域结构 | 研究笔记称其为该部分精度最高的方法 |
| 神经网络基准 | `/Users/gxs/Desktop/project` 和桌面“符号回归1”系列中的 Python 文件 | 来自双级残差神经网络复现，不是 PhySINDy 版本 |
| 中期报告 | `/Users/gxs/Documents/Codex/2026-11-19/11/outputs` 下多个 DOCX/PDF 版本 | 仅报告到 V2；存在多轮排版和重复副本 |
| 扩展研究 | `/Users/gxs/Documents/Codex/2026-10-04/yo/outputs` 中的研究报告、数学提纲、三问实验说明 | 覆盖 V3/V4/V5、WNMF 与后续规律检验 |

## V1-V5 核对表

| 版本 | 对应文件 | 原始方法 | 遇到的问题 | 修改内容 | 已知实验结果 | 证据状态 |
|---|---|---|---|---|---|---|
| V1 | `traditional_sindy.py`；`traditional_sindy_poly3.csv`、`poly5.csv`、`poly5e.csv` | 不含物理先验的多项式/初等函数库 + 标准 STLSQ | 候选库越大精度越高，但非零项分别占满 10/10、21/21、30/30；高次项和外推稳定性不足 | V2 引入保号对数与物理函数核 | DP_right0：R2 0.9310/0.9904/0.9971，MAPE 21.83%/7.29%/4.55%，非零项 10/21/30 | **强**：用户明确确认；代码、结果表和中期报告一致 |
| V2 | `physindy_peakmape.py` | 保号对数变换；高斯/erf/erfc 物理核；核中心与尺度可学习；变量投影外层 + 加权 STLSQ 内层；Peak/Valley MAPE | 17 列库存在精确共线；阈值未随列尺度归一化；硬阈值使外层目标不连续；随机重启未固定 | 补跑缺失算例后得到 DP_right0～8 九算例直接结果 | R2 均值约 0.9935，MAPE 均值约 4.78%，Peak5% MAPE 均值约 4.40%，平均 12.89 个非零项 | **强**：脚本文件头明确写为 v2；报告表与当前直接结果在 R2/Peak5% 上接近，但项数和耗时不同 |
| V3 | `physindy_v3.py` | V2 的变量投影框架 | V2 的四项结构性问题 | 去掉 erfc 共线列；列单位化后按贡献剪枝；外层改成平滑岭回归；坐标无量纲化、固定种子；加随机划分和分块评估 | `physindy_v3_results.csv` 当前有 3 行；固定划分 MAPE 均值约 4.26%，Peak5% MAPE 均值约 3.40%，平均约 10.33 项 | **强**：文件头明确列出 V2→V3 的修复项 |
| V4 | `physindy_v4.py` | 对数域物理因子库 + 变量投影 + 列归一化贡献剪枝 | V2/V3 在对数域直接放入高斯/erf/erfc，反变换后出现非物理的 `exp(erf(...))` 等结构 | 对数域改用 `log(erfc)` 等物理剖面的对数，使原域表达式成为物理因子乘积；增加数值稳定的 `log10_erfc` | `physindy_v4_results.csv` 当前有 8 行；测试 MAPE 均值约 3.86%，Peak5% MAPE 均值约 2.07%，平均 8 项，平均约 6.2 秒 | **强**：文件头明确写为 v4，结果表与报告数字吻合 |
| V5 | `physindy_v5_law.py` | V4 的物理因子拟合扩展到同族数据 | 逐份拟合无法回答不同工艺参数之间的共同规律 | 令 `u=y-N` 对齐数据，检验是否重合为一条母曲线；提取不同浓度面位置、扩散长度和统一表达式 | 原结果表有 16 行，其中重复收录 `DP_right1_副本2.csv`；删除重复算例后复跑得到 15 行，R2 均值约 0.9955、MAPE 均值约 7.57%、Peak5% MAPE 均值约 3.08% | **强**：文件头明确写为 v5；建议以去重后的 15 算例结果为审计口径 |

## 主要不一致与待确认项

1. **探索分支不属于正式 V1。** `improved_sindy.py` 能生成 `sindy_improved_results`，但用户已确认正式 V1 是传统 SINDy；该分支应保留为方法探索记录，不要写进 V1 版本。
2. **V2 报告表与直接结果表不是同一次完整运行。** 当前 `physindy_v2_results.csv` 只有 6 行；补跑缺失三个算例后，R2 和 Peak5% 接近报告值，但项数和耗时仍不同。
3. **代码包 README 有版本描述冲突。** README 把 `physindy_v3.py` 说成“第一版（V2 原始实现）”，但该脚本文件头明确写的是“V3：修复 V2 的 4 个结构性问题”。版本判断应以脚本文件头、结果表和研究笔记交叉核对。
4. **`runsindy1.py` 至 `runsindy4.py` 不是 V1-V4 的正式版本号。** 这些是 2026-08-24 连续迭代的早期原型，不能与后来 `physindy_v2` 至 `physindy_v5` 混用编号。
5. **`runKAN.py` 名不副实。** 文件名像 KAN，文件头实际写的是 SINDy 最终整合版；用途不能仅凭文件名判断。
6. **数据参数含义待确认。** DP/DN/PXB/PXP 的缩写、文件名参数、工艺条件，以及 `z` 是单一杂质浓度还是净掺杂，现有资料均不足以下定论。
7. **个人贡献口径已确认。** 用户全权负责项目；另外两位同学主要参与实验执行和记录整理。申请材料仍需按具体工作边界准确表述。
8. **数据公开权限待确认。** 原始 CSV、代码和导师提供的框架是否允许进入私有/公开仓库，需要导师或团队确认。

## 直接结果表摘录

下列数值为文件内逐行数值的简单平均，不是正式统一口径；V1 的原始 MAPE 与后续指标定义不同，禁止跨版本直接比较。

- V1（3 次库）: 9 行；R2 均值 0.9533；MAPE 均值 16.4649；n_terms 均值 8.8889（traditional_sindy_poly3.csv）
- V1（5 次库）: 9 行；R2 均值 0.9904；MAPE 均值 6.3123；n_terms 均值 20.5556（traditional_sindy_poly5.csv）
- V1（5 次 + 初等函数）: 9 行；R2 均值 0.9967；MAPE 均值 3.6928；n_terms 均值 29.5556（traditional_sindy_poly5e.csv）
- 探索分支（当前代码复跑）: 6 行；R2 均值 0.9687；Peak_MAPE 均值 1.1761（V1_当前代码复跑_早期结果.csv）
- 探索分支（评审文档引用）: 6 行；R2 均值 0.9897；Peak_MAPE 均值 0.6057（V1_评审文档引用结果.csv）
- V2（DP0-8 合并复跑）: 9 行；R2_test 均值 0.9935；MAPE_test 均值 4.7844；Peak_MAPE_5pct 均值 4.4011；n_nonzero 均值 12.8889（V2_DP0-8_九算例复跑.csv）
- V3（DP_right1 复跑）: 1 行；R2_fixed 均值 0.9972；MAPE_fixed 均值 4.2518；Peak_MAPE_5%_fixed 均值 3.1219（V3_DP_right1_复跑.csv）
- V4（DP0-8 统一复跑）: 9 行；test_R² 均值 0.9957；test_MAPE 均值 3.9403；test_Peak5%_MAPE 均值 2.1770；n_terms 均值 8.0000（V4_DP0-8_九算例复跑.csv）
- V5（DP 去重复跑）: 15 行；R² 均值 0.9955；MAPE 均值 7.5714；Peak5%_MAPE 均值 3.0829（V5_DP去重十五算例复跑.csv）

## 建议的下一步

1. 先确认 V1 命名、V2 的 9 行结果来源，以及你本人负责的部分。
2. 在不修改原文件的前提下建立一个新的私有工作副本。
3. 只把原始数据、五版正式代码、直接结果表、核心图表和报告纳入仓库；`runsindy1-4`、`v6-v22`、`pdfbuild` 作为实验档案，不进入主目录。
4. 完成每个版本的可运行性检查后，再决定 README、作品集和简历中可写的指标与贡献边界。
