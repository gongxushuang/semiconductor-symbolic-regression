# 半导体掺杂浓度场：物理先验 SINDy 研究

本仓库是半导体掺杂浓度建模项目的本地私有整理版。它用于保存可追溯的代码、结果和版本说明，不包含原始数据，也没有配置远程 GitHub 仓库。

## 研究问题

传统 TCAD 工艺仿真能够给出器件内部的掺杂浓度场，但单次计算成本高，难以支撑大规模工艺参数扫描。本项目研究如何用符号回归从仿真数据中得到显式、可解释且具有一定外推能力的浓度场表达式。

项目以 SINDy 为基础，逐步引入扩散方程的解析函数、保号对数变换、可学习物理核、变量投影、稀疏回归和同族数据平移律。

## 当前版本关系

| 版本 | 作用 | 文件 |
|---|---|---|
| V1 | 传统 SINDy 多项式/初等函数库与 STLSQ 基线 | `src/v1/traditional_sindy.py` |
| V2 | 保号对数、可平移/缩放核、变量投影、加权 STLSQ | `src/v2/physindy_peakmape.py` |
| V3 | 去除共线项、列归一化贡献阈值、平滑外层和可复现划分 | `src/core/physindy_v3.py` |
| V4 | 在对数域使用物理剖面的对数，使公式成为物理因子乘积 | `src/core/physindy_v4.py` |
| V5 | 从逐份拟合推进到同族数据的平移律、母曲线和扩散长度 | `src/core/physindy_v5_law.py` |

物理函数库、峰区加权和 Divide-and-Reduce 位于 `src/experiments/divide_reduce/`，这是真实探索分支，但不属于正式 V1～V5 编号。

## 已验证结果

- V3、V4 的核心脚本在当前环境可复现。
- V4 在 DP_right0～DP_right8 九个唯一算例上的复跑结果为：平均 R2 0.9957，平均全局 MAPE 3.94%，平均 Peak5% MAPE 2.18%，每个算例均保留 8 项。
- V5 去除重复算例后，在 15 个 DP 算例上复跑得到平均 R2 0.9955、平均 MAPE 7.57%。
- V5 母曲线约为 `L = 7.66 μm`，`log10(z) = 15.7317 + log10 erfc((u-2.3792)/7.6599)`。
- 上述结果衡量的是代理模型与 TCAD 仿真数据之间的误差，不代表与实验测量值的误差。

## 目录

```text
src/
  v1/           V1 传统 SINDy 与三档候选库
  v2/           V2 物理函数核
  core/         V3、V4、V5、WNMF
  experiments/  Divide-and-Reduce 分支，以及外推、不变性、可证伪实验
results/        各版本直接结果和复跑结果
figures/        可追溯的核心图表
docs/           项目说明、版本历史、证据与待确认事项
data/           原始数据放置说明，不提交原始 CSV
notebooks/      当前为空；源资料中没有发现 .ipynb
```

## 环境

核心实验已在 Python 3.13 上复现，使用：

- NumPy 2.4.3
- pandas 2.3.3
- SciPy 1.17.1
- scikit-learn 1.8.0
- Matplotlib 3.11.0

安装依赖：

```bash
python3 -m pip install -r requirements.txt
```

## 运行示例

数据默认从 `BNU_SOI_DIR` 读取：

```bash
export BNU_SOI_DIR="/path/to/BNU_SOI"
```

V4 单算例：

```bash
python3 src/core/physindy_v4.py \
  "$BNU_SOI_DIR/DP/DP_right1.csv"
```

V4 九个 DP 算例：

```bash
python3 src/core/physindy_v4.py \
  "$BNU_SOI_DIR"/DP/DP_right{0..8}.csv
```

V5 去重后的 DP 数据目录：

```bash
python3 src/core/physindy_v5_law.py "$BNU_SOI_DIR/DP"
```

V5 会在当前工作目录写入 `physindy_v5_law.csv`。运行前应确保 `DP` 目录不包含 `DP_right1_副本2.csv`，否则同一算例会被重复计权。

传统 SINDy：

```bash
python3 src/v1/traditional_sindy.py \
  "$BNU_SOI_DIR/DP/DP_right0.csv"
```

## 数据与公开边界

原始数据约 928 MB，当前没有纳入仓库。代码、数据和导师提供的框架能否公开尚未确认；在获得授权前，本仓库只作为本地私有版本使用。

## 已知限制

1. DP、DN、PXB、PXP 四个缩写的物理含义尚待确认。
2. 文件名中的数字目前只能推断为与几何平移有关的参数，尚无仿真方说明。
3. `z` 是单一杂质浓度还是净掺杂浓度尚未确认。
4. 物理先验 Divide-and-Reduce 探索分支的评审结果与当前代码之间缺少一次可追溯的代码或配置变更。
5. 中期报告的 V2 表格与当前直接结果表不是同一次运行的完整对应，引用时需注明复跑口径。

## 个人贡献

按用户确认口径：用户全权负责项目；另外两位同学主要参与实验执行和记录整理。申请材料中的具体表述仍应与实际分工保持一致。

