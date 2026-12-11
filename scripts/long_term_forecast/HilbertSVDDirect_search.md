# HilbertSVDDirect 全数据集搜参

在项目根目录运行（使用当前 Python/conda 环境）：

```bash
nohup bash scripts/long_term_forecast/HilbertSVDDirect_search.sh > hilbert_search.nohup.log 2>&1 < /dev/null &
echo $!
tail -f hilbert_search.nohup.log
```

默认输出目录为 `search_results/HilbertSVDDirect_all/`。同一命令重复启动会跳过已完成任务，失败或中断任务从第一轮重新训练；同一输出目录有进程锁，防止重复启动。完成任务以状态文件和 checkpoint 为准，单有 checkpoint 不代表完成。

## 实验设置

- 数据集：ETTh1、ETTh2、ETTm1、ETTm2、Weather、ECL、NN5、Wind、Solar、Exchange、US_Birth、ZafNoo。
- 预测长度：NN5 为 24/36/48/60，其余为 96/192/336/720。
- 首先评估输入长度 192/336/720，固定参数为 `phase_energy=0.7, d_model=64, learning_rate=0.001, dropout=0.1, weight_decay=0`。这一阶段不搜参。
- 随后只在输入长度 96 搜参。默认 12 组（基准组 + 固定随机种子抽取的 11 组）；每组完整遍历 12 个数据集及其 4 个预测长度，然后进入下一组。
- 搜参空间见 `HilbertSVDDirect_search.json`，共 144 个组合，默认并非穷举。随机种子为 2021。
- 每个数据集/预测长度单独按最小验证集 MSE 选优，全部候选成功后才测试获胜配置。测试指标不参与搜索排序。搜索期间仅训练和验证。
- 最多 50 epochs，patience=10，cosine 学习率，grad_clip=1，FP32，单 GPU 串行运行。batch 沿用各数据集脚本：ECL/Solar=16，Weather/NN5/ZafNoo=32，其余=64。label_len=48。
- SVD 使用全部训练历史窗口校准；没有采样或截短训练数据。
- NN5 共 791 行，标准 70% 训练段为 553 行，无法训练输入长度 720。对应 4 个任务记为 skipped 并写明原因；192/336 可行。不会改变切分或填充数据来伪造 720 的结果。
- 默认合计 576 次搜索训练 + 140 次长输入训练，随后测试 48 个搜索赢家。正式训练可能持续较长时间，以日志进度为准。

## 输出与续跑

- `plan.json`：全部参数、任务、数据检查信息、源代码摘要及环境版本。
- `summary.csv`：每完成一个任务即刷新，可查看验证 MSE、测试 MSE/MAE、best epoch、状态、耗时和 checkpoint。
- `best_by_dataset_horizon.json`：96 搜索的验证集最优参数。
- `best_test_results.json`：获胜参数的测试指标。
- `jobs/<任务名>/checkpoints/`：checkpoint 和逐 epoch 的 `training_summary.json`。

日志与测试结果分别写入项目根目录下的 `logs/`、`test_results/`，采用相同分组：

```text
logs/HilbertSVDDirect/<实验名_路径摘要>/<数据集>/<阶段_参数组>/L96_H96/
  config.json                # 参数与训练配置
  command.json               # 可复现的实际训练命令
  launch.log                 # 导入或启动阶段错误
  train/HilbertSVDDirect/...  # 训练详细日志
  test/HilbertSVDDirect/...   # 赢家复测日志（不会覆盖训练日志）
  training_summary.json      # 逐 epoch 验证指标
  status.json / test.json

test_results/HilbertSVDDirect/<实验名_路径摘要>/<数据集>/<阶段_参数组>/L96_H96/
  config.json
  status.json / test.json
  metrics.npy                # MAE/MSE/RMSE/MAPE/MSPE
  metrics.json               # 同一指标的可读 JSON
```

参数目录示例：`search_t00_energy0.7_dm64_lr0.001_drop0.1_wd0.0`；固定参数长输入的前缀为 `long_t00`。同名实验目录在不同路径下运行也会分开保存。两个根目录的实验目录中均同步保存 `plan.json`、`environment.json`、`summary.csv` 和最优参数/测试结果 JSON。checkpoint 和续跑状态仍保存在 `--output` 指定目录。

搜索候选仅有训练/验证日志与状态；选优后，获胜参数目录才生成测试指标。固定参数长输入任务在训练后直接生成测试指标。`metrics/` 子目录同时保留 run.py 原生 setting 命名的指标文件。

默认启用 `--metrics_only`，逐批按元素累计指标，不保存大型 pred/true 数组或 PDF。指标在数据集标准化尺度上计算，与默认评估一致；真值为零导致 MAPE/MSPE 非有限时，JSON/CSV 中记为空值，MSE/MAE 正常保留。标准 run.py 不带此选项时保持原有完整输出。

配置、源码、依赖或数据变化后应指定新的 `--output`，避免把不同实验误当作续跑。程序检测到不一致会拒绝复用目录。不会自动安装或升级依赖；缺少依赖时先运行 `python -m pip install -r requirements-hilbertsvd.txt`。

## 可选命令

```bash
# 只检查环境、数据和计划，不训练
bash scripts/long_term_forecast/HilbertSVDDirect_search.sh --check-only

# 改成 24 组搜索，并写入另一个实验目录
nohup bash scripts/long_term_forecast/HilbertSVDDirect_search.sh \
  --trials 24 --output search_results/HilbertSVDDirect_24 > hilbert_24.nohup.log 2>&1 &

# 只搜索 seq_len=96，12 组参数，每组覆盖全部数据集
nohup bash scripts/long_term_forecast/HilbertSVDDirect_search.sh \
  --mode search --trials 12 --output search_results/HilbertSVDDirect_search96 \
  > logs/HilbertSVDDirect_search96.nohup.log 2>&1 < /dev/null &

# 固定一组参数，依次跑 seq_len=192/336/720，覆盖全部数据集
nohup bash scripts/long_term_forecast/HilbertSVDDirect_search.sh \
  --mode long --long-lengths 192 336 720 --output search_results/HilbertSVDDirect_long192_336_720 \
  > logs/HilbertSVDDirect_long192_336_720.nohup.log 2>&1 < /dev/null &

# 三个长输入各跑 1 epoch 的端到端检查，不能当作收敛后的正式效果
bash scripts/long_term_forecast/HilbertSVDDirect_search.sh \
  --mode long --datasets ETTh1 --pred-lens 96 --epochs 1 --patience 1 \
  --output search_results/HilbertSVDDirect_smoke
```

支持环境变量 `PYTHON`、`GPU`、`SEARCH_TRIALS`、`TRAIN_EPOCHS`、`PATIENCE`、`OUTPUT_DIR`；命令行同名选项优先。数据集、预测长度、固定参数的正式配置已在脚本中明确指定，不受旧的 `SEQ_LEN`/`AUTO_SEARCH` 等环境变量影响。

首次使用重定向到 logs 的命令前执行 `mkdir -p logs`。只有一张 GPU 时建议两个任务依次运行。旧版本输出目录中的计划包含旧代码摘要，更新脚本后请使用上述新的输出目录，不要复用旧的试跑目录。
