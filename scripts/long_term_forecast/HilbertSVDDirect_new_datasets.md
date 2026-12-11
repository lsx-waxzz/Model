# NN5、US_Birth、ZafNoo

三个 CSV 已检查：均包含可解析的 `date` 列，时间严格递增、等间隔且无重复；数值列没有缺失值或无穷值，可直接使用现有 `Dataset_Custom`，无需另存、补值或重采样。

| 数据集 | 文件 | 行数 | 通道数 | 频率 | 预测长度 |
| --- | --- | ---: | ---: | --- | --- |
| NN5 | `dataset/NN5/nn5.csv` | 791 | 111 | 每日 | 24、36、48、60 |
| US_Birth | `dataset/US_Birth/us_births.csv` | 7305 | 1 | 每日 | 96、192、336、720 |
| ZafNoo | `dataset/ZafNoo/ZafNoo.csv` | 19225 | 11 | 每 30 分钟 | 96、192、336、720 |

NN5 使用输入长度 `36`、`label_len=18`；US_Birth 和 ZafNoo 使用输入长度 `96`、`label_len=48`。均使用 `features=M`。NN5、ZafNoo 的 batch size 为 32，US_Birth 为 64；其他训练参数沿用现有脚本：`d_model=64`、`dropout=0.1`、学习率 `0.001`、最多 50 轮、早停 patience 10、cosine 学习率调度。保留现有脚本预设：Direct 的 phase energy 为 0.7，并启用 `--new_output`；DirectNoGate 的 phase energy 为 0.9。

按时间顺序划分训练/验证/测试集（70%/10%/20%）。标准化器只在训练段拟合；验证和测试沿用训练统计量，窗口可读取边界之前的历史。相位基底仅由全部训练历史窗口校准。

脚本显式指定现有目标列，防止加载器寻找默认 `OT`：NN5 为 `T111`，US_Birth 为 `channel_1`，ZafNoo 为 `ZAF_NOO_E3_IRR_Mdo_Jt_2`。`features=M` 仍预测全部通道；加载器将目标列排在最后。ZafNoo 原始时间的秒数偏移保留，实际间隔为 30 分钟。

所有要求的预测长度都有非空训练、验证和测试窗口。US_Birth 在预测长度 720 时有 12 个验证窗口，沿用同一划分规则。

在项目根目录的 Bash 中运行，每个脚本依次训练并测试四个预测长度，不执行搜索：

```bash
conda activate base

bash scripts/long_term_forecast/NN5_script/HilbertSVDDirect.sh
bash scripts/long_term_forecast/NN5_script/HilbertSVDDirectNoGate.sh

bash scripts/long_term_forecast/US_Birth_script/HilbertSVDDirect.sh
bash scripts/long_term_forecast/US_Birth_script/HilbertSVDDirectNoGate.sh

bash scripts/long_term_forecast/ZafNoo_script/HilbertSVDDirect.sh
bash scripts/long_term_forecast/ZafNoo_script/HilbertSVDDirectNoGate.sh
```

脚本使用当前环境的 `python`。日志沿用 CSV 文件名作为数据集名，训练、测试、指标和异常一起写入：

```text
logs/<模型>/nn5/nn5_36_24.log
logs/<模型>/us_births/us_births_96_96.log
logs/<模型>/ZafNoo/ZafNoo_96_96.log
```

其他预测长度替换末尾数字即可。相同模型、数据集、输入长度和预测长度再次运行会覆盖对应日志。checkpoint 仍分别保存于 `checkpoints/hilbert_svd_direct/` 和 `checkpoints/hilbert_svd_direct_no_gate/`。

PowerShell 入口也已加入这三个数据集，例如 `./scripts/long_term_forecast/HilbertSVDDirectNoGate.ps1 -Dataset NN5`。
