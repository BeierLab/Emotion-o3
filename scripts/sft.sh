#!/usr/bin/env bash
set -eu -o pipefail
: "${MEDIA_ROOT:?Set MEDIA_ROOT to the media directory}"
: "${MODEL:?Set MODEL to a Qwen2.5-Omni full checkpoint}"
OUTPUT_DIR=${OUTPUT_DIR:-outputs/sft}
LOG_DIR=$OUTPUT_DIR/tensorboard
exec torchrun --standalone --nproc_per_node=1 --module emotion_o3.sft \
  --media_root "$MEDIA_ROOT" \
  --deepspeed configs/sft.json \
  --model_name_or_path "$MODEL" \
  --data_path data/meg/train.jsonl \
  --output_dir "${OUTPUT_DIR}" \
  --model_max_length 20480 \
  --use_audio_in_video false \
  --video_fps 5 \
  --video_max_frames 48 \
  --video_max_pixels 16384 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-5 \
  --lr_scheduler_type linear \
  --warmup_ratio 0 \
  --weight_decay 0 \
  --max_grad_norm 1.0 \
  --bf16 true \
  --tf32 true \
  --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --attn_implementation sdpa \
  --logging_steps 2 \
  --logging_dir "${LOG_DIR}" \
  --report_to tensorboard \
  --save_strategy epoch \
  --save_total_limit 2 \
  --save_only_model true \
  --dataloader_num_workers 0 \
  --remove_unused_columns false \
  --seed 42 \
  --data_seed 42 \
  --overwrite_output_dir false
