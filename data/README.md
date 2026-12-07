# 原始数据放置说明

原始数据不随仓库提交。

建议通过环境变量指定数据目录：

```bash
export BNU_SOI_DIR="/path/to/BNU_SOI"
```

预期结构：

```text
BNU_SOI/
  DP/
  DN/
  PXB/
  PXP/
  ONE/
```

唯一数据共 127 个 CSV：

- DP：15
- DN：13
- PXB：49
- PXP：49
- ONE：1

现有主数据目录中另有 `DP_right1_副本2.csv`，它与 `DP_right1.csv` 完全相同，不应参与平均指标。

