#!/usr/bin/env bash
# Start the AgentDoG judge with vLLM's OpenAI-compatible server, in the background, on the same GPU as training.
# Start it BEFORE training so the two vLLM instances get their memory in a fixed order (DESIGN.md section 9).
#
#   bash scripts/start_judge.sh [MODEL] [GPU_FRACTION] [PORT]
#   bash scripts/start_judge.sh AI45Research/AgentDoG1.5-Qwen3.5-0.8B 0.10 8000   # smoke test / R3
#
# AgentDoG 1.5 checkpoints are Qwen3_5ForConditionalGeneration (they carry a vision tower). Image/video inputs are
# disabled to save memory; if your vLLM version rejects the flag, rerun with JUDGE_NO_MM_LIMIT=1.
set -euo pipefail

MODEL="${1:-AI45Research/AgentDoG1.5-Qwen3.5-2B}"
UTIL="${2:-0.12}"
PORT="${3:-8000}"
LOG="${JUDGE_LOG:-judge_server.log}"

EXTRA_ARGS=(--limit-mm-per-prompt '{"image": 0, "video": 0}')
if [[ "${JUDGE_NO_MM_LIMIT:-0}" == "1" ]]; then
  EXTRA_ARGS=()
fi

# setsid: own session, so interrupting a notebook cell (SIGINT to its process group) does not kill the judge.
# The first start on a new GPU type compiles Triton kernels and can take 10+ minutes on a T4; later starts reuse the cache.
nohup setsid vllm serve "$MODEL" \
  --served-model-name judge \
  --port "$PORT" \
  --max-model-len 16384 \
  --gpu-memory-utilization "$UTIL" \
  --max-num-seqs 64 \
  --max-logprobs 20 \
  "${EXTRA_ARGS[@]}" > "$LOG" 2>&1 &

echo $! > judge_server.pid
echo "Judge server starting: model=$MODEL pid=$(cat judge_server.pid) port=$PORT log=$LOG"
