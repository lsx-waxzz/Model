# 可学习温度门控：96 / 720 分批并行搜参

仅新增脚本，不修改现有模型、训练入口或其他实验。运行对象为当前
`HilbertSVDDirectFixedGate`，门控仍为 `sigmoid(bias - h / exp(log_temperature))`。

默认从324种组合中固定随机种子抽取32种唯一配置，第一组始终为当前基线：

| 参数 | 候选值 |
| --- | --- |
| phase_energy | 0.7, 0.8, 0.9, 0.95 |
| d_model | 32, 64, 128 |
| learning_rate | 0.0001, 0.0003, 0.001 |
| dropout | 0, 0.1, 0.2 |
| weight_decay | 0, 0.0001, 0.001 |

每种配置覆盖除Traffic以外的13个数据集、seq_len={96,720}、pred_len={96,192,336,720}。
现有切分下每组89个有效任务，15个NN5/ILI组合跳过。默认共2848次训练，另有480个跳过记录。
50 epochs、patience=10、cosine、seed=2021、各数据集 batch_size 与当前实验一致。

每批处理4种配置，该批全部结束后再处理下一批；任意时刻最多5个训练任务。
队列在批内交错配置，并为不同配置轮换数据集顺序，从而同时运行不同配置和数据集。
不把所有数据集一次性启动。某任务失败不会阻断其他任务。
所有候选只训练和验证，绝不使用测试集选参。完成全部32组后，按每个
`(dataset, seq_len, pred_len)` 的验证MSE选择最优配置，最多89个胜出模型单独测试并保存预测图。
若某组还有失败任务，不将其临时最佳称作最终最佳；记录到 incomplete_groups.json，恢复后重试。

## 启动

```bash
cd /home/jovyan/Time-Series-Library
mkdir -p logs/HilbertSVDDirectFixedGate_search
launcher_log=$(mktemp logs/HilbertSVDDirectFixedGate_search/launcher_XXXXXXXX.log)
nohup bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.sh \
  --trials 32 --trial-batch-size 4 --parallel 5 --gpu 0 \
  > "$launcher_log" 2>&1 < /dev/null &
echo "PID=$! LOG=$launcher_log"
```

若要避免与已有实验争用同一GPU，在参数中加 `--wait-pids PID1 PID2`。
启动器仅等待这些进程退出，不向它们发送任何信号；识别PID复用。
等待期间会准备计划和源码快照，但不启动训练。仅在同一GPU上限制并发无法保证不降低旧实验吞吐。

其他选项：`--datasets ETTh1 ETTh2`、`--seq-lens 96 192 336 720`、`--pred-lens 96 192 336 720`、
`--epochs 50`、`--patience 10`、`--plot-count 8`、`--space PATH`。
温度本身由训练学习，没有固定尺度搜参项。

## 扩展到四种输入长度、64组配置，并复用旧结果

`--trials 64` 在相同候选空间和 seed=2021 下保留原先32组作为前缀，再增加32组。
64组中 d_model=32/64/128 分别有24/23/17组。可以指定
`--seq-lens 96 192 336 720`，四种长度各自独立选优；Traffic仍默认排除。

```bash
nohup bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.sh \
  --trials 64 --seq-lens 96 192 336 720 \
  --trial-batch-size 4 --parallel 5 --gpu 0 \
  --reuse-from PREVIOUS_RUN_ID --wait-pids PREVIOUS_LAUNCHER_PID \
  > "$(mktemp logs/HilbertSVDDirectFixedGate_search/expanded_XXXXXXXX.log)" 2>&1 < /dev/null &
```

当前运行中的计划不会热更新。上述新实验先等待旧启动器结束，再读取旧实验每个任务的
status.json，复用已完成、检查点存在且训练配置一致的结果；失败或缺失任务重新训练。
验证模型/训练源码哈希、训练轮数、早停、随机种子、CPU/GPU模式及数据文件元信息。
候选编号、参数、数据集和输入/预测长度必须一致才复用。
只导入元信息，旧检查点保持原路径并只读加载，因此复用后不要删除原实验目录。
新训练、测试、图及汇总都保存到新的run目录；不会覆盖原始结果。

默认13个数据集下，四种长度×64组共有11456个有效训练组合。
若原96/720的32组均完成，可复用2848个，实际新增8608个。
`--dry-run` 仅验证兼容性并保存计划；真正的复用在等待结束后进行。

## 输出与恢复

```text
logs/HilbertSVDDirectFixedGate_search/<run_id>/
  plan.json, source/, summary.csv, summary.json
  best_by_dataset_length_horizon.json, best_test_results.json, incomplete_groups.json
  trial_XX/<dataset>/L96_H96/
    status.json, test_status.json
    train_<unique>/command.json, launch.log, train/, checkpoints/, training_summary.json
    test_<unique>/metrics/, metrics.json, train/
test_results/HilbertSVDDirectFixedGate_search/<run_id>/
  trial_XX/<dataset>/L96_H96/test_<unique>/<setting>/*.pdf
```

每次默认新建时间戳+随机后缀目录，已有 `--run-id` 被拒绝。子进程执行该次实验保存的
源码快照，读取原始数据绝对路径，不占用旧实验日志/检查点目录。
每个最佳模型默认8张均匀选取测试批次的最后通道预测图。

中断后可以用新启动日志恢复同一个RUN_ID：

```bash
nohup bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.sh \
  --resume YOUR_RUN_ID --parallel 5 --trial-batch-size 4 --gpu 0 \
  > "$(mktemp logs/HilbertSVDDirectFixedGate_search/resume_XXXXXXXX.log)" 2>&1 < /dev/null &
```

恢复时原搜参配置、数据切分和源码快照保持一致；只允许调整并发、批大小、GPU和等待PID。
已完成且检查点存在的任务跳过，失败任务从第1轮重训到新的attempt目录，保留旧失败日志。
文件锁防止同一搜索被两个启动器同时写入。SIGTERM/SIGINT只终止本启动器自己的子任务。

`--dry-run` 创建计划和快照而不启动训练，可用 `--resume` 执行该计划。

CPU小规模检查：

```bash
bash scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.sh \
  --datasets ETTh1 ETTh2 --seq-lens 96 --pred-lens 96 \
  --trials 2 --trial-batch-size 1 --parallel 2 --epochs 1 --plot-count 2 --cpu
```
