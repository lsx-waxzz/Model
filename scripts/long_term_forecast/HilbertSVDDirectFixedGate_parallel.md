# HilbertSVDDirectFixedGate 可学习温度门控并行实验

新模型文件：`models/HilbertSVDDirectFixedGate.py`。原 `HilbertSVDDirect.py` 不修改。

唯一模型公式变化：

```text
temperature = exp(gate_log_temperature)
alpha(h) = sigmoid(gate_bias - h / temperature)
```

`gate_log_temperature` 是模型的可学习参数，由优化器更新并保存在检查点中。
温度始终为正，初值为96，计算时使用 epsilon 下界保护；`gate_bias` 初值为2，也可学习。
同一模型的门控随 h 单调不增，温度越大衰减越慢，不依赖 seq_len 或 pred_len。
不再有固定尺度配置项，也不再使用独立的 gate_decay。
为保留启动入口，文件和模型名称仍为 HilbertSVDDirectFixedGate；门控温度并非固定值。
这版模型不能直接加载之前固定尺度版本的检查点，脚本会创建新的独立实验目录。

默认覆盖14个本地预测数据集：ETTh1、ETTh2、ETTm1、ETTm2、Weather、ECL、NN5、
Wind、Solar、Exchange、US_Birth、ZafNoo、Traffic、ILI。每个数据集尝试
seq_len ∈ {96,192,336,720} × pred_len ∈ {96,192,336,720}，共224个组合。
不替换 NN5/ILI 的预测长度，不修改训练/验证/测试切分；无法构成窗口的组合记录为
`skipped` 并注明原因。NN5 的验证集只有80行，因而本次网格全部跳过。

沿用当前固定参数：phase_energy=0.7、d_model=64、lr=0.001、dropout=0.1、
weight_decay=0、grad_clip=1、50 epochs、patience=10、cosine、seed=2021。
batch_size 沿用 `scripts/run_hilbert.py` 的各数据集配置，无 AMP。

从项目根目录执行：

```bash
mkdir -p logs/HilbertSVDDirectFixedGate
launcher_log=$(mktemp logs/HilbertSVDDirectFixedGate/launcher_XXXXXXXX.log)
nohup bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_parallel.sh \
  --parallel 3 --gpu 0 > "$launcher_log" 2>&1 < /dev/null &
echo "PID=$! LOG=$launcher_log"
```

`--parallel 3` 表示同一GPU同时运行最多3个数据集，每个数据集内部顺序跑16个组合。
数据集结束后自动调度下一个；失败任务会记录错误并继续其他组合。
可改为2或4调整并发。所有任务共享指定GPU，并发提高不保证吞吐一定提升。
向启动器PID发送 SIGTERM/SIGINT 会终止当前子任务，并将未运行任务标为 cancelled。

每次启动创建北京时间戳和随机后缀组成的新目录；也可指定 `--run-id NAME`，
已有名称会被拒绝，避免覆盖。目录结构：

```text
logs/HilbertSVDDirectFixedGate/<run_id>/
  plan.json, commands.json, summary.csv, summary.json, source/
  <dataset>/L<seq_len>_H<pred_len>/
    command.json, config.json, status.json, launch.log
    training_summary.json, metrics.json, metrics/, checkpoints/, train/
test_results/HilbertSVDDirectFixedGate/<run_id>/
  <dataset>/L<seq_len>_H<pred_len>/<setting>/*.pdf
```

summary 在每个组合结束后更新，包含验证MSE、测试MSE/MAE/RMSE、最佳轮次、状态和错误。
指标完整遍历测试集并按元素累计；每个组合默认保存8张均匀选取测试批次的预测图，
绘制该批首个样本的最后一个通道，包含历史、真实未来和预测未来。
不保存巨大的全测试集 pred.npy/true.npy。`--plot-count` 控制图数。

预览全部组合，不启动训练：

```bash
bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_parallel.sh --dry-run
```

小规模检查（另建独立输出目录）：

```bash
bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_parallel.sh \
  --datasets ETTh1 ETTh2 --seq-lens 96 --pred-lens 96 --epochs 1 --parallel 2 --plot-count 2
```

默认新建实验，不自动续跑旧结果。实际训练需使用同一套源码，运行期间不要修改模型或训练入口。
