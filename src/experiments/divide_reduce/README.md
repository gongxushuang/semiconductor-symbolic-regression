# 物理先验 Divide-and-Reduce 探索分支

本目录不是正式 V1～V5 中的任何一版，而是项目中实际运行过的探索分支。

`improved_sindy.py` 包含：

- 多项式、误差函数、指数和高斯函数组成的物理相关库；
- 峰区加权；
- Global base + Gaussian-gated Peak Residual；
- 阈值扫描、函数筛选和复杂度/物理惩罚；
- Baseline、Physical Library、Peak Weighted、Divide-and-Reduce 四种消融结构。

评审文档记录的六算例平均 Peak MAPE 为 0.6057%，但当前代码复现出的另一轮结果为 1.1761%。在补齐缺失配置前，不在申请材料中把它写成可复现的正式成果。

