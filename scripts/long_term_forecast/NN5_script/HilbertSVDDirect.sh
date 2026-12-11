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
seq_len=36
label_len=18
d_model=64
batch_size=32
learning_rate=0.001
train_epochs=50
patience=10

# NN5: forecast 24 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/NN5/ \
  --data_path nn5.csv \
  --model_id "NN5_${seq_len}_24" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target T111 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 24 \
  --enc_in 111 \
  --dec_in 111 \
  --c_out 111 \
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

# NN5: forecast 36 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/NN5/ \
  --data_path nn5.csv \
  --model_id "NN5_${seq_len}_36" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target T111 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 36 \
  --enc_in 111 \
  --dec_in 111 \
  --c_out 111 \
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

# NN5: forecast 48 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/NN5/ \
  --data_path nn5.csv \
  --model_id "NN5_${seq_len}_48" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target T111 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 48 \
  --enc_in 111 \
  --dec_in 111 \
  --c_out 111 \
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

# NN5: forecast 60 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/NN5/ \
  --data_path nn5.csv \
  --model_id "NN5_${seq_len}_60" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target T111 \
  --freq d \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 60 \
  --enc_in 111 \
  --dec_in 111 \
  --c_out 111 \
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
