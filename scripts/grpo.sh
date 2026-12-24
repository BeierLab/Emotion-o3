#!/usr/bin/env bash
set -euo pipefail
: "${MEDIA_ROOT:?Set MEDIA_ROOT to the media directory}"
: "${MODEL:?Set MODEL to a local exported thinker checkpoint}"
export MM_IMAGE_LIMIT=16 MM_AUDIO_LIMIT=17 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
exec torchrun --standalone --nproc_per_node="${NPROC:-4}" --module emotion_o3.grpo \
  --model "$MODEL" --data data/meg/grpo.jsonl --output "${OUTPUT_DIR:-outputs/grpo}" \
  --deepspeed configs/grpo.json "$@"
