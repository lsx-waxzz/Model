#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}/../../.."
# Use the active environment (for example: conda activate base).
# Set PYTHON explicitly only when another interpreter is intended.
python_bin="${PYTHON:-python}"

# Edit these defaults as in the other model scripts.
# Each command below trains and tests one horizon through run.py.
model_name=HilbertSVDDirect
seq_len=96
label_len=48
d_model=64
batch_size=64
learning_rate=0.001
train_epochs=50
patience=10

# US_Birth: forecast 96 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/US_Birth/ \
  --data_path us_births.csv \
  --model_id "US_Birth_${seq_len}_96" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target channel_1 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 96 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --d_model "$d_model" \
  --dropout 0.1 \
  --new_output --phase_energy 0.7 \
  --phase_init_batch_size "$batch_size" \
  --batch_size "$batch_size" \
  --learning_rate "$learning_rate" \
  --train_epochs "$train_epochs" \
  --patience "$patience" \
  --lradj cosine \
  --weight_decay 0 \
  --grad_clip 1 \
  --random_seed 2021 \
  --torch_threads 2 \
  --num_workers 0 \
  --checkpoints ./checkpoints/hilbert_svd_direct/ \
  --des direct_phase_prediction \
  --use_gpu "${USE_GPU:-true}" \
  --gpu "${GPU:-0}" \
  --log_dir "${LOG_DIR:-./logs}" \
  --itr 1 \
  "$@"

# US_Birth: forecast 192 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/US_Birth/ \
  --data_path us_births.csv \
  --model_id "US_Birth_${seq_len}_192" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target channel_1 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 192 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --d_model "$d_model" \
  --dropout 0.1 \
  --new_output --phase_energy 0.7 \
  --phase_init_batch_size "$batch_size" \
  --batch_size "$batch_size" \
  --learning_rate "$learning_rate" \
  --train_epochs "$train_epochs" \
  --patience "$patience" \
  --lradj cosine \
  --weight_decay 0 \
  --grad_clip 1 \
  --random_seed 2021 \
  --torch_threads 2 \
  --num_workers 0 \
  --checkpoints ./checkpoints/hilbert_svd_direct/ \
  --des direct_phase_prediction \
  --use_gpu "${USE_GPU:-true}" \
  --gpu "${GPU:-0}" \
  --log_dir "${LOG_DIR:-./logs}" \
  --itr 1 \
  "$@"

# US_Birth: forecast 336 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/US_Birth/ \
  --data_path us_births.csv \
  --model_id "US_Birth_${seq_len}_336" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target channel_1 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 336 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --d_model "$d_model" \
  --dropout 0.1 \
  --new_output --phase_energy 0.7 \
  --phase_init_batch_size "$batch_size" \
  --batch_size "$batch_size" \
  --learning_rate "$learning_rate" \
  --train_epochs "$train_epochs" \
  --patience "$patience" \
  --lradj cosine \
  --weight_decay 0 \
  --grad_clip 1 \
  --random_seed 2021 \
  --torch_threads 2 \
  --num_workers 0 \
  --checkpoints ./checkpoints/hilbert_svd_direct/ \
  --des direct_phase_prediction \
  --use_gpu "${USE_GPU:-true}" \
  --gpu "${GPU:-0}" \
  --log_dir "${LOG_DIR:-./logs}" \
  --itr 1 \
  "$@"

# US_Birth: forecast 720 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/US_Birth/ \
  --data_path us_births.csv \
  --model_id "US_Birth_${seq_len}_720" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target channel_1 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 720 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --d_model "$d_model" \
  --dropout 0.1 \
  --new_output --phase_energy 0.7 \
  --phase_init_batch_size "$batch_size" \
  --batch_size "$batch_size" \
  --learning_rate "$learning_rate" \
  --train_epochs "$train_epochs" \
  --patience "$patience" \
  --lradj cosine \
  --weight_decay 0 \
  --grad_clip 1 \
  --random_seed 2021 \
  --torch_threads 2 \
  --num_workers 0 \
  --checkpoints ./checkpoints/hilbert_svd_direct/ \
  --des direct_phase_prediction \
  --use_gpu "${USE_GPU:-true}" \
  --gpu "${GPU:-0}" \
  --log_dir "${LOG_DIR:-./logs}" \
  --itr 1 \
  "$@"
