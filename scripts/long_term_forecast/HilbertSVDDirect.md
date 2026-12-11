# HilbertSVDDirect 运行脚本

全数据集后台搜参入口：`HilbertSVDDirect_search.sh`。仅在 `seq_len=96` 搜参，另外用固定参数评估 `192/336/720`，支持断点续跑和指标汇总。启动命令及 NN5 长窗口限制见 [搜参说明](HilbertSVDDirect_search.md)。

模型直接预测绝对 `G/E`，重构后用 horizon 门与平均相位增量先验融合。两个相位头采用可训练的均值外推初始化，详见[模型说明](../../models/HilbertSVDDirect.md)。

在项目根目录的 Bash 中直接运行：

```bash
conda activate base
bash scripts/long_term_forecast/ETT_script/HilbertSVDDirect_ETTh1.sh
```

每个脚本依次训练并测试四个预测长度，不执行搜索。脚本使用当前环境的 `python`；可通过 `PYTHON` 指定解释器。输入长度、label 长度、batch size、学习率、训练轮数等参数均继承对应的现有数据集脚本。

| 数据集 | Bash 脚本（相对于 `scripts/long_term_forecast/`） | 输入长度 | 预测长度 |
| --- | --- | ---: | --- |
| ETTh1 | `ETT_script/HilbertSVDDirect_ETTh1.sh` | 96 | 96、192、336、720 |
| ETTh2 | `ETT_script/HilbertSVDDirect_ETTh2.sh` | 96 | 96、192、336、720 |
| ETTm1 | `ETT_script/HilbertSVDDirect_ETTm1.sh` | 96 | 96、192、336、720 |
| ETTm2 | `ETT_script/HilbertSVDDirect_ETTm2.sh` | 96 | 96、192、336、720 |
| Electricity | `ECL_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| Exchange | `Exchange_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| Traffic | `Traffic_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| Weather | `Weather_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| ILI | `ILI_script/HilbertSVDDirect.sh` | 36 | 24、36、48、60 |
| NN5 | `NN5_script/HilbertSVDDirect.sh` | 36 | 24、36、48、60 |
| US_Birth | `US_Birth_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| ZafNoo | `ZafNoo_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| Wind | `Wind_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |
| Solar | `Solar_script/HilbertSVDDirect.sh` | 96 | 96、192、336、720 |

Wind/Solar 的数据处理与全部数据集能量谱见 [Wind / Solar 说明](Wind_Solar.md)。

NN5、US_Birth、ZafNoo 的数据格式、通道和目标列沿用[新增数据集流程](HilbertSVDDirect_new_datasets.md)。

脚本默认使用 `--phase_energy 0.7 --new_output`。每次启动一个预测长度的实验，都会创建带能量阈值、时间戳和唯一编号的运行目录。训练、验证、测试指标及异常写入同一日志，例如：

```text
logs/energy_0.7_<时间戳>_<唯一编号>/HilbertSVDDirect/ETTh1/ETTh1_96_96.log
results/energy_0.7_<时间戳>_<唯一编号>/<setting>/metrics.npy
results/energy_0.7_<时间戳>_<唯一编号>/<setting>/pred.npy
results/energy_0.7_<时间戳>_<唯一编号>/<setting>/true.npy
test_results/energy_0.7_<时间戳>_<唯一编号>/<setting>/0.pdf
```

同一次实验的三个输出目录共用相同运行标识；重复运行相同配置也会新建目录，不覆盖已有日志、结果或图表。Checkpoint 路径及命名规则保持不变，使用 `checkpoints/hilbert_svd_direct/`。直接调用 `run.py` 时需添加 `--new_output` 才启用此行为。

PowerShell 入口也支持全部 14 个数据集：

```powershell
.\scripts\long_term_forecast\HilbertSVDDirect.ps1 -Dataset NN5
.\scripts\long_term_forecast\HilbertSVDDirect.ps1 -Dataset ETTh1 -PredLens 96 -DryRun
```

可在 Bash 命令后追加现有训练参数，例如 `--train_epochs 1`；`--is_training 0` 用于测试已有的匹配 checkpoint。
