# HilbertSVDDirectLearnable

基于 `HilbertSVDDirect.py` 独立保存的模型。保持原有历史均值先验、
随 horizon 变化的可学习 gate、相位/幅度 MLP 和信号解码器。
原文件不变。完整 SVD 基仍只从所有训练历史窗口估计，验证和测试不参与校准。

## 可学习能量阈值与 r

- `tau = sigmoid(energy_logit)`，能量阈值范围 `(0, 1)`，默认初始化 0.7。
- `r = C * sigmoid(rank_logit)`，连续秩预算范围 `(0, C)`。
  默认从初始能量阈值对应的硬秩初始化，边界比例限制为 `[0.01, 0.99]`。
  `--phase_rank_init` 可以指定初始值，0 表示自动。单通道数据也能学习衰减。
- 令 `e_i = s_i² / sum(s²)`，`m_i = sum_{j<=i}(e_j) - e_i/2`。
  第 i 个模式（i 从 1 开始）的权重为：

  `w_i = sigmoid((tau - m_i) / T_energy) * sigmoid((r - (i - 0.5)) / T_rank)`。

  默认 `T_energy=0.05`、`T_rank=1.0`，两者为固定平滑温度。
  能量中点给每个奇异模式提供平滑阈值边界，不是原硬截断的精确等价式。
  两个可学习标量直接由预测 MSE 反向传播更新；无整数取整、无 `.item()` 截断训练图。

完整基 U 保存到 checkpoint，令 `B = U diag(sqrt(w))`：

`G = B.T D; E = D - B G`

`D_hat = B F_G(G) + (I - B B.T) F_E(E)`

之后沿用原模型的 gate、相位累积和解码流程。软选择下 `B B.T` 不是正交投影，
仍有 `D = B G + E`，但不保证 `B.T E = 0`。训练和测试使用相同软选择，
不在测试时突然改为硬秩。这个实现学习的是全局模型参数，不是每个输入窗口的额外网络。

`selected_rank` / `rank` 只保留校准时的初始硬秩和校准标记，不参与切片。
`learnable_rank` 才是可学习的 r；`sum(w)` 是实际有效软秩，二者不能混同。
每轮 `training_summary.json` 记录参数轨迹；最佳验证 checkpoint 的参数另存
`best_spectral_selection`、`learned_selection.json`，并汇总至 CSV/JSON。

## 批量运行

```bash
bash scripts/long_term_forecast/HilbertSVDDirectLearnable.sh
```

默认数据：ETTh1、ETTh2、ETTm1、ETTm2、ECL、Weather、Exchange、ILI、
US_Birth、ZafNoo、Solar、NN5；seq_len 为 96/720。
ILI、NN5 预测长度 24/36/48/60，其他数据集 96/192/336/720。
共 96 个组合：88 个可运行，ILI/NN5 的 8 个 seq_len=720 组合因训练行数不足跳过。
保留原始时间切分、不补数据、不缩短用户指定的 seq_len。

固定一组超参数：energy_init=0.7，d_model=64，lr=0.001，dropout=0.1，
weight_decay=0，梯度裁剪 1，cosine 调度，seed=2021，最多 50 epochs、patience=20。
批大小沿用项目数据集设置（ECL/Solar=16，Weather/ILI/NN5/ZafNoo=32，其余=64）。
默认 6 个独立训练任务并行、每进程 CPU 线程 2；全部历史窗口参与基校准。
任务按数据集轮转排队，任意任务结束立即补位；同一数据集的不同组合也能并行，
避免最后只剩大数据集时被限制为单进程。实际 GPU 利用率取决于校准/数据加载/训练阶段。

每次创建北京时间戳加随机后缀的新目录，已存在的 run-id 会被拒绝：

- `logs/HilbertSVDDirectLearnable/<run_id>/`：计划、代码快照、汇总、训练日志、指标和 checkpoint。
- `test_results/HilbertSVDDirectLearnable/<run_id>/`：每个可运行组合最多 8 张测试预测 PDF。

`summary.csv` / `summary.json` 每完成一组自动更新；失败和跳过均有原因。
测试指标覆盖完整测试集（流式累计），仅图片选取代表性窗口；不保存大型 pred/true 数组。
支持 `--dry-run`、`--datasets`、`--seq-lens`、`--pred-lens`、`--run-id`、
`--epochs`、`--patience`、`--parallel`；`PYTHON` 环境变量可覆盖解释器。

后台启动（命令由用户执行，本次未启动实验）：

```bash
cd /home/jovyan/Time-Series-Library
mkdir -p logs/HilbertSVDDirectLearnable
launch_log=$(mktemp logs/HilbertSVDDirectLearnable/launcher_XXXXXX.log)
nohup bash scripts/long_term_forecast/HilbertSVDDirectLearnable.sh \
  --parallel 6 --gpu 0 > "$launch_log" 2>&1 < /dev/null &
echo "PID=$!  启动日志=$launch_log"
tail -f "$launch_log"
```

另开终端 `watch -n 2 nvidia-smi` 查看运行时利用率。
24GB RTX 4090 默认使用 6 路并发，未实测整批实验的显存峰值和 GPU 利用率；
完整训练基校准使用 CPU float64，校准期间 GPU 利用率可能较低。

## 比较能量阈值初值 0.8 / 0.9

```bash
launch_log=$(mktemp logs/HilbertSVDDirectLearnable/energy_sweep_XXXXXX.log)
nohup bash scripts/long_term_forecast/HilbertSVDDirectLearnable_energy_sweep.sh \
  --parallel 6 --gpu 0 --patience 20 > "$launch_log" 2>&1 < /dev/null &
echo "PID=$! 日志=$launch_log"
```

依次运行 0.8、0.9，每组内部 6 路动态并行。每个初值仍有 88 个有效组合、
8 个跳过组合；其他超参数不变。`r` 仍采用既有的自动初始化规则，
因此其初值随初始能量阈值对应的硬秩变化，然后两个参数一起学习。
每组自动创建 `energy0.8_<时间戳>_<随机后缀>` 或 `energy0.9_...` 目录，
分别保存在 logs / test_results 下，配置文件会记录实际初值。
普通启动器也支持单独运行 `--phase-energy 0.8` 或 `--phase-energy 0.9`。
批量脚本使用自动 run-id；不要给两组传相同的 `--run-id`。
