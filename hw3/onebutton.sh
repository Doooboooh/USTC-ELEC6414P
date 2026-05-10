#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-all}"
DATA_DIR="${DATA_DIR:-data/simple/poet}"
ALLOWED_LINE_LENGTHS="${ALLOWED_LINE_LENGTHS:-5,7}"
ALLOWED_FORMS="${ALLOWED_FORMS:-4,8}"
TARGET_LINE_LENGTH="${TARGET_LINE_LENGTH:-5}"
TARGET_FORM="${TARGET_FORM:-4}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-20}"
BATCH_SIZE="${BATCH_SIZE:-}"
TASK_TAG="${TARGET_LINE_LENGTH}yan_${TARGET_FORM}ju"

COMMON_ARGS=(
  --data-dir "$DATA_DIR"
  --epochs "$EPOCHS"
  --patience "$PATIENCE"
  --allowed-line-lengths "$ALLOWED_LINE_LENGTHS"
  --allowed-forms "$ALLOWED_FORMS"
  --target-line-length "$TARGET_LINE_LENGTH"
  --target-form "$TARGET_FORM"
)

run_lstm_small() {
  echo "===== Run: lstm_small ====="
  local batch_size="${BATCH_SIZE:-128}"
  python main.py \
    --model lstm \
    --batch-size "$batch_size" \
    --lr 2e-3 \
    --embed-dim 128 \
    --hidden-dim 256 \
    --num-layers 2 \
    --dropout 0.3 \
    --checkpoint-path "checkpoints/lstm_small_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/lstm_small_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

run_lstm_medium() {
  echo "===== Run: lstm_medium ====="
  local batch_size="${BATCH_SIZE:-128}"
  python main.py \
    --model lstm \
    --batch-size "$batch_size" \
    --lr 2e-3 \
    --embed-dim 256 \
    --hidden-dim 512 \
    --num-layers 2 \
    --dropout 0.25 \
    --checkpoint-path "checkpoints/lstm_medium_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/lstm_medium_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

run_lstm_large() {
  echo "===== Run: lstm_large ====="
  local batch_size="${BATCH_SIZE:-64}"
  python main.py \
    --model lstm \
    --batch-size "$batch_size" \
    --lr 1e-3 \
    --embed-dim 256 \
    --hidden-dim 768 \
    --num-layers 3 \
    --dropout 0.2 \
    --checkpoint-path "checkpoints/lstm_large_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/lstm_large_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

run_transformer_small() {
  echo "===== Run: transformer_small ====="
  local batch_size="${BATCH_SIZE:-64}"
  python main.py \
    --model transformer \
    --batch-size "$batch_size" \
    --lr 1e-3 \
    --embed-dim 128 \
    --num-heads 4 \
    --num-layers 2 \
    --ff-dim 512 \
    --dropout 0.2 \
    --checkpoint-path "checkpoints/transformer_small_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/transformer_small_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

run_transformer_medium() {
  echo "===== Run: transformer_medium ====="
  local batch_size="${BATCH_SIZE:-32}"
  python main.py \
    --model transformer \
    --batch-size "$batch_size" \
    --lr 8e-4 \
    --embed-dim 256 \
    --num-heads 8 \
    --num-layers 4 \
    --ff-dim 1024 \
    --dropout 0.2 \
    --checkpoint-path "checkpoints/transformer_medium_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/transformer_medium_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

run_transformer_large() {
  echo "===== Run: transformer_large ====="
  local batch_size="${BATCH_SIZE:-16}"
  python main.py \
    --model transformer \
    --batch-size "$batch_size" \
    --lr 5e-4 \
    --embed-dim 512 \
    --num-heads 8 \
    --num-layers 6 \
    --ff-dim 2048 \
    --dropout 0.1 \
    --checkpoint-path "checkpoints/transformer_large_${TASK_TAG}_best.pt" \
    --loss-plot "outputs/transformer_large_${TASK_TAG}_loss_curve.png" \
    "${COMMON_ARGS[@]}"
}

mkdir -p checkpoints outputs

case "$MODE" in
  lstm)
    run_lstm_small
    run_lstm_medium
    run_lstm_large
    ;;
  transformer)
    run_transformer_small
    run_transformer_medium
    run_transformer_large
    ;;
  all)
    run_lstm_small
    run_lstm_medium
    run_lstm_large
    run_transformer_small
    run_transformer_medium
    run_transformer_large
    ;;
  lstm_small)
    run_lstm_small
    ;;
  lstm_medium)
    run_lstm_medium
    ;;
  lstm_large)
    run_lstm_large
    ;;
  transformer_small)
    run_transformer_small
    ;;
  transformer_medium)
    run_transformer_medium
    ;;
  transformer_large)
    run_transformer_large
    ;;
  *)
    echo "Usage: bash onebutton.sh [all|lstm|transformer|lstm_small|lstm_medium|lstm_large|transformer_small|transformer_medium|transformer_large]"
    exit 1
    ;;
esac
