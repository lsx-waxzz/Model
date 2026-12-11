# Wind / Solar 运行与能量谱

在项目根目录的 Bash 中，选择需要的模型脚本运行。输入长度为 `96`，不进行 search。Wind 的两个脚本及 Solar 的 Direct 脚本包含预测长度 `96、192、336、720`；Solar 的 DirectNoGate 脚本保留现有的 `336、720` 补跑设置。

```bash
conda activate base

bash scripts/long_term_forecast/Wind_script/HilbertSVDDirect.sh
bash scripts/long_term_forecast/Wind_script/HilbertSVDDirectNoGate.sh

bash scripts/long_term_forecast/Solar_script/HilbertSVDDirect.sh
bash scripts/long_term_forecast/Solar_script/HilbertSVDDirectNoGate.sh
```

使用当前环境的 `python`，也可用 `PYTHON` 指定解释器。脚本自动切换到项目根目录，参数和训练/测试流程沿用对应模型的其他数据集脚本。

| 数据集 | CSV | 通道数 | 频率 | batch size | target |
| --- | --- | ---: | --- | ---: | --- |
| Wind | `dataset/Wind/Wind.csv` | 7 | 15min | 64 | target |
| Solar | `dataset/Solar/Solar.csv` | 137 | 10min | 16 | channel_137 |

均为 `features=M`，预测全部通道。target 用于匹配通用加载器的列排序。加载器按时间划分训练/验证/测试集为 70%/10%/20%，标准化只拟合训练集。

Wind 原文件已经是宽表，保留原数据。Solar 原始 `date,data,cols` 长表已转换成 `date,channel_1,...,channel_137` 宽表；保留原始 7,200,720 个观测，得到 52,560 个时间点。固定时区偏移去除后保留原本的本地时刻，不重采样、不插值。原文件备份为 `dataset/Solar/Solar_raw.csv`，处理报告为同目录的 `preparation_report.json`。

重新检查数据（已处理过的宽表不会再次转换）：

```bash
python scripts/prepare_wind_solar.py
```

训练和测试输出写入同一个日志，规则仍是 `logs/<模型>/<数据集>/<数据集>_<seq_len>_<pred_len>.log`，相同配置重跑会覆盖，例如：

```text
logs/HilbertSVDDirect/Wind/Wind_96_336.log
logs/HilbertSVDDirectNoGate/Solar/Solar_96_720.log
```

## 全部 14 个预测数据集的奇异值能量谱

```bash
python scripts/plot_hilbert_energy.py
```

默认输出到 `results/phase_svd_energy/`：

- `all_datasets_energy.png` / `.svg`：所有数据集的双轴总览。
- `<数据集>_energy.png` / `.svg`：单数据集高清图和矢量图。
- `summary.csv`：90% 最小 rank、首个及前五个模式的能量占比。
- `spectrum_values.csv`：所有奇异值、各自能量占比和累计能量。
- `<数据集>_spectrum.json`：完整谱、训练窗口数、输入配置、数据和校准代码 SHA256。

蓝柱对应左轴，表示按奇异值降序排列的 `σᵢ² / Σσⱼ²`；橙线对应右轴，表示累计能量。绿色横虚线标记 90%，竖点线与标注显示首次达到 90% 的 rank。

这里绘制的是**模型实际用于共享基校准的相位增量矩阵谱**：在全部训练历史窗口上计算 Hilbert 相位增量，按通道减去全局均值，再进行 SVD 等价的 float64 散布矩阵特征分解。没有使用验证/测试数据，也没有抽样。Direct 与 DirectNoGate 的这部分计算一致，因此每个数据集只生成一套图。图中使用默认输入长度及最短预测长度（ILI/NN5 为 L=36、H=24，其余 L=96、H=96）；改变窗口设置可能改变谱。柱状图的左轴按各自数据自适应，右轴统一为 0–105%。

是否由少数模式主导应以实际结果为准；图不会强制呈现低秩。US_Birth 只有一个通道，其 100% 能量不能用于说明跨通道压缩。

只画部分数据集，或在数据及校准代码未变时复用已验证谱：

```bash
python scripts/plot_hilbert_energy.py --datasets Wind Solar
python scripts/plot_hilbert_energy.py --reuse
```

若希望保留原有总览，绘制子集时用 `--output_dir` 指定另一个目录。
