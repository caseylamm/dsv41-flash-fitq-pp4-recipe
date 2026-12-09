#!/usr/bin/env bash
# Portable Pipeline-Parallel (PP=4, TP=1) launcher for DeepSeek-V4.1-Flash-1017-FITQ
# Designed for 4x 64 GiB GPUs over PCIe Gen2 x4 (zero TP all-reduces).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-dsv41-fitq-pp4}"
IMAGE="${IMAGE:?Set IMAGE to your FITQ-enabled vLLM Docker image}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your DeepSeek-V4.1-Flash-1017-FITQ directory}"
ENGRAM_DIR="${ENGRAM_DIR:-$MODEL_DIR}"
FITQ_EXT_SO="${FITQ_EXT_SO:-}"
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache/vllm-dsv41-fitq}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MAX_LEN="${MAX_LEN:-131072}"
GPU_UTIL="${GPU_UTIL:-0.96}"
MEMORY_LIMIT="${MEMORY_LIMIT:-48g}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41-flash-fitq}"

mkdir -p "$CACHE_DIR"

EXTRA_MOUNTS=()
if [[ -n "$FITQ_EXT_SO" && -f "$FITQ_EXT_SO" ]]; then
  EXTRA_MOUNTS+=(-v "${FITQ_EXT_SO}:/opt/vllm-src/vllm/_fitq_C.abi3.so:ro")
fi

# Graceful stop to avoid pinned-memory leaks on NVIDIA GPUs
docker stop -t 60 "$CONTAINER_NAME" 2>/dev/null || true
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

exec docker run -d --name "$CONTAINER_NAME" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --memory="$MEMORY_LIMIT" \
  --ipc=host \
  --shm-size=16g \
  --network=host \
  -v "${MODEL_DIR}:/models/dsv41:ro" \
  -v "${ENGRAM_DIR}:/models/dsv41-engram:ro" \
  -v "${HERE}/patches/dsv41_attention_pp4.py:/opt/vllm-src/vllm/models/deepseek_v41/attention.py:ro" \
  -v "${HERE}/patches/dsv41_model_pp4.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/model.py:ro" \
  -v "${HERE}/patches/dspark_utils_fitq.py:/opt/vllm-src/vllm/v1/worker/gpu/spec_decode/dspark/utils.py:ro" \
  -v "${HERE}/patches/fitq_quant_packed.py:/opt/vllm-src/vllm/sm80/kernels/fitq/quant.py:ro" \
  -v "${HERE}/patches/pp_hop_fast.py:/opt/vllm-src/vllm/sm80/worker/pp_hop.py:ro" \
  -v "${HERE}/patches/sm80_attn_fused_pp.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_fused.py:ro" \
  -v "${HERE}/patches/sm80_attn_pipeline_pp.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_pipeline.py:ro" \
  "${EXTRA_MOUNTS[@]}" \
  -v "${CACHE_DIR}:/root/.cache" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_FITQ_VERIFY_SHA256=0 \
  -e VLLM_FITQ_HYBRID_BF16="${VLLM_FITQ_HYBRID_BF16:-1}" \
  -e VLLM_CUDAGRAPH_ESTIMATE_SPLIT=1 \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-9,11,11,9}" \
  -e VLLM_PP_PACKED_HOP="${VLLM_PP_PACKED_HOP:-1}" \
  -e VLLM_PP_HOP_NO_METADATA="${VLLM_PP_HOP_NO_METADATA:-1}" \
  -e VLLM_PP_SPLIT_DRAFT_EVENT="${VLLM_PP_SPLIT_DRAFT_EVENT:-1}" \
  -e VLLM_PP_SPREAD_DECODES="${VLLM_PP_SPREAD_DECODES:-1}" \
  -e VLLM_PP_HOP_QUANT="${VLLM_PP_HOP_QUANT:-int8}" \
  -e VLLM_DEEPSEEK_V41_ATTN_PIPELINE=1 \
  -e VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_ROUTE=1 \
  -e VLLM_DEEPSEEK_V41_GATE_GEMV=1 \
  -e VLLM_DEEPSEEK_V41_ROUTER_MMA=1 \
  -e VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH=1 \
  -e VLLM_DEEPSEEK_V41_SWA_META_BATCH=1 \
  -e VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM=1 \
  -e VLLM_DSPARK_DEPTH_HINT='full=7,5;base=5,5' \
  -e VLLM_DSPARK_PER_K_WIDTH=1 \
  -e VLLM_ENGRAM_PLACEMENT="${VLLM_ENGRAM_PLACEMENT:-ssd}" \
  -e VLLM_ENGRAM_ROW_CACHE_GIB="${VLLM_ENGRAM_ROW_CACHE_GIB:-14}" \
  -e VLLM_FAIR_PREFILL_SHORT_BYPASS=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  "$IMAGE" \
  serve /models/dsv41 \
  --host "$HOST" --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format fitq \
  --pipeline-parallel-size 4 \
  --tensor-parallel-size 1 \
  --kv-cache-dtype bfloat16 \
  --hf-overrides '{"engram_table_dir":"/models/dsv41-engram"}' \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 8 \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}" \
  --limit-mm-per-prompt '{"image":1}' \
  --prefill-chunk-with-decodes 512 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching \
  --async-scheduling \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --exclude-tools-when-tool-choice-none \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,3,4,5,6,8,9,10,12,14,15,16,18,20,21,24,25,28,30,32,35,36,40,42,48]}' \
  --speculative-config '{"method":"dspark","model":"/models/dsv41-engram","num_speculative_tokens":7,"adaptive_k":{"by_load":[7,5,5,5,5,5,5,5,1,2,3,4,5],"draft_by_load":true},"enable_adaptive_verification":false}'
