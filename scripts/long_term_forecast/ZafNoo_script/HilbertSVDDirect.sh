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
batch_size=32
learning_rate=0.001
train_epochs=50
patience=10

# ZafNoo: forecast 96 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ZafNoo/ \
  --data_path ZafNoo.csv \
  --model_id "ZafNoo_${seq_len}_96" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target ZAF_NOO_E3_IRR_Mdo_Jt_2 \
  --freq 30min \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 96 \
  --enc_in 11 \
  --dec_in 11 \
  --c_out 11 \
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

# ZafNoo: forecast 192 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ZafNoo/ \
  --data_path ZafNoo.csv \
  --model_id "ZafNoo_${seq_len}_192" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target ZAF_NOO_E3_IRR_Mdo_Jt_2 \
  --freq 30min \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 192 \
  --enc_in 11 \
  --dec_in 11 \
  --c_out 11 \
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

# ZafNoo: forecast 336 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ZafNoo/ \
  --data_path ZafNoo.csv \
  --model_id "ZafNoo_${seq_len}_336" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target ZAF_NOO_E3_IRR_Mdo_Jt_2 \
  --freq 30min \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 336 \
  --enc_in 11 \
  --dec_in 11 \
  --c_out 11 \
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

# ZafNoo: forecast 720 steps.
"${python_bin}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ZafNoo/ \
  --data_path ZafNoo.csv \
  --model_id "ZafNoo_${seq_len}_720" \
  --model "$model_name" \
  --data custom \
  --features M \
  --target ZAF_NOO_E3_IRR_Mdo_Jt_2 \
  --freq 30min \
  --seq_len "$seq_len" \
  --label_len "$label_len" \
  --pred_len 720 \
  --enc_in 11 \
  --dec_in 11 \
  --c_out 11 \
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
