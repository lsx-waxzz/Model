# HilbertSVDDirectNoGate 运行脚本

这是[直接预测模型的 horizon 门控消融版本](../../models/HilbertSVDDirectNoGate.md)。在项目根目录的 Bash 中运行：

```bash
conda activate base
bash scripts/long_term_forecast/ETT_script/HilbertSVDDirectNoGate_ETTh1.sh
```

每个脚本依次训练并测试四个预测长度，不执行搜索。默认使用当前环境的 `python`，参数、数据处理和原有 `HilbertSVDDirect` 对应脚本一致。

| 数据集 | 脚本（相对于 `scripts/long_term_forecast/`） | 输入长度 | 预测长度 |
| --- | --- | ---: | --- |
| ETTh1 | `ETT_script/HilbertSVDDirectNoGate_ETTh1.sh` | 96 | 96、192、336、720 |
| ETTh2 | `ETT_script/HilbertSVDDirectNoGate_ETTh2.sh` | 96 | 96、192、336、720 |
| ETTm1 | `ETT_script/HilbertSVDDirectNoGate_ETTm1.sh` | 96 | 96、192、336、720 |
| ETTm2 | `ETT_script/HilbertSVDDirectNoGate_ETTm2.sh` | 96 | 96、192、336、720 |
| Electricity | `ECL_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| Exchange | `Exchange_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| Traffic | `Traffic_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| Weather | `Weather_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| ILI | `ILI_script/HilbertSVDDirectNoGate.sh` | 36 | 24、36、48、60 |
| NN5 | `NN5_script/HilbertSVDDirectNoGate.sh` | 36 | 24、36、48、60 |
| US_Birth | `US_Birth_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| ZafNoo | `ZafNoo_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| Wind | `Wind_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |
| Solar | `Solar_script/HilbertSVDDirectNoGate.sh` | 96 | 96、192、336、720 |

Wind/Solar 的数据处理与全部数据集能量谱见 [Wind / Solar 说明](Wind_Solar.md)。

训练及测试输出写入同一日志，命名规则保持一致，例如：

```text
logs/HilbertSVDDirectNoGate/ETTh1/ETTh1_96_96.log
logs/HilbertSVDDirectNoGate/nn5/nn5_36_24.log
logs/HilbertSVDDirectNoGate/ZafNoo/ZafNoo_96_192.log
```

同配置再次运行会覆盖对应日志。Checkpoint 保存至独立目录 `checkpoints/hilbert_svd_direct_no_gate/`。

也提供 PowerShell 入口：

```powershell
.\scripts\long_term_forecast\HilbertSVDDirectNoGate.ps1 -Dataset NN5
.\scripts\long_term_forecast\HilbertSVDDirectNoGate.ps1 -Dataset ETTh1 -PredLens 96 -DryRun
```
