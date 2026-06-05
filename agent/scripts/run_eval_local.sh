#!/bin/bash
# Run DR-Tulu agent evaluations locally, end to end (no Beaker).
#
# Mirrors beaker/run_eval.sh but adapted for a dev box:
#   - loads API keys from agent/.env
#   - auto-detects GPU count (2 GPUs -> search+browse agents; 1 GPU -> search only)
#   - reuses services that are already listening (won't relaunch / won't kill them)
#   - optional one-shot environment setup (SETUP=true)
#
# Layout when 2 GPUs are available:
#   GPU 0  ->  vLLM search agent  (rl-research/DR-Tulu-8B)  :30001
#   GPU 1  ->  vLLM browse agent  (Qwen/Qwen3-8B)           :30002
#   (CPU)  ->  MCP tool backend                             :8000
# With 1 GPU the browse agent is skipped and use_browse_agent=false.
#
# Usage:
#   ./scripts/run_eval_local.sh                              # 5 simpleqa examples
#   TASKS="simpleqa healthbench" NUM_EXAMPLES=10 ./scripts/run_eval_local.sh
#   SETUP=true ./scripts/run_eval_local.sh                   # build .venv first
#   KEEP_SERVICES=true ./scripts/run_eval_local.sh           # leave services up on exit
set -uo pipefail

# ---------------------------------------------------------------------------
# Locate the agent dir (this script lives in agent/scripts/)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$AGENT_DIR"

# ---------------------------------------------------------------------------
# Configuration (override via env)
# ---------------------------------------------------------------------------
TASKS="${TASKS:-simpleqa}"
NUM_EXAMPLES="${NUM_EXAMPLES:-5}"
MAX_CONCURRENT="${MAX_CONCURRENT:-5}"
SEARCH_MODEL="${SEARCH_MODEL:-rl-research/DR-Tulu-8B}"
# Tokenizer for the model under test. Defaults to SEARCH_MODEL (the repo/path
# normally ships its own tokenizer); override for models that don't.
SEARCH_TOKENIZER="${SEARCH_TOKENIZER:-$SEARCH_MODEL}"
# Name vLLM serves the search model under, and the name the client requests via
# litellm. Default to the basename so a filesystem path (e.g. /weka/oe-adapt-...)
# is NOT used as the litellm model id: the client's commercial-vs-selfhosted
# detector does naive substring matching, and a path like ".../oe-adapt-..."
# trips the "ada" (OpenAI) pattern, misrouting to the commercial API. A clean
# basename keeps it on the self-hosted (hosted_vllm) path.
SEARCH_SERVED_NAME="${SEARCH_SERVED_NAME:-$(basename "$SEARCH_MODEL")}"
BROWSE_MODEL="${BROWSE_MODEL:-Qwen/Qwen3-8B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
CONFIG="${CONFIG:-workflows/auto_search_sft.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$AGENT_DIR/eval_output}"
LOG_DIR="${LOG_DIR:-$AGENT_DIR/eval_logs}"
SEARCH_PORT="${SEARCH_PORT:-30001}"
BROWSE_PORT="${BROWSE_PORT:-30002}"
MCP_PORT="${MCP_PORT:-8000}"
SERVICE_WAIT_TRIES="${SERVICE_WAIT_TRIES:-180}"   # x10s
SETUP="${SETUP:-false}"
KEEP_SERVICES="${KEEP_SERVICES:-false}"

RESULT_DIR="$OUTPUT_DIR"
mkdir -p "$RESULT_DIR" "$LOG_DIR"

# ---------------------------------------------------------------------------
# Optional: build the .venv exactly like Dockerfile.eval
# ---------------------------------------------------------------------------
if [ "$SETUP" = "true" ] || [ ! -d .venv ]; then
    echo ">>> Setting up .venv (cu128-pinned stack)"
    command -v uv >/dev/null 2>&1 || { echo "!!! 'uv' not found; install from https://astral.sh/uv"; exit 1; }
    [ -d .venv ] || uv venv --python 3.10 .venv
    source .venv/bin/activate
    uv pip install -e .
    uv pip install "vllm==0.19.1" "torch==2.10.0" "torchvision==0.25.0" "torchaudio==2.10.0" \
        --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    uv pip uninstall unclecode-litellm >/dev/null 2>&1 || true
    uv pip install --force-reinstall --no-deps "litellm==1.86.2"
else
    source .venv/bin/activate
fi

# Triton JITs a CUDA helper that needs Python.h; warn early if it's missing.
PYINC="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)"
if [ -n "$PYINC" ] && [ ! -f "$PYINC/Python.h" ]; then
    echo "!!! WARNING: $PYINC/Python.h missing — vLLM may fail to start."
    echo "    Fix: sudo apt-get install -y python3.10-dev"
fi

# ---------------------------------------------------------------------------
# Load API keys from .env (dr_agent also does this, but make them visible here)
# ---------------------------------------------------------------------------
if [ -f .env ]; then
    set -a; source .env; set +a
fi
if [ -z "${SERPER_API_KEY:-}" ]; then
    echo "!!! SERPER_API_KEY is not set (agent/.env). Search will return nothing."
    exit 1
fi

# ---------------------------------------------------------------------------
# Decide topology from available GPUs
# ---------------------------------------------------------------------------
NUM_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
NUM_GPUS="${NUM_GPUS:-0}"
if [ "$NUM_GPUS" -ge 2 ]; then
    USE_BROWSE_AGENT=true
else
    USE_BROWSE_AGENT=false
fi
# Default config overrides depend on topology unless the caller set them.
if [ -z "${CONFIG_OVERRIDES:-}" ]; then
    CONFIG_OVERRIDES="use_browse_agent=${USE_BROWSE_AGENT},search_agent_max_tool_calls=10,browse_tool_name=jina"
fi
# Always point the client at the served name (NOT the path), and load the
# tokenizer from SEARCH_TOKENIZER (a path is fine for the HF tokenizer loader).
# Appended last so they win over any earlier values.
CONFIG_OVERRIDES="${CONFIG_OVERRIDES},search_agent_model_name=${SEARCH_SERVED_NAME},search_agent_tokenizer_name=${SEARCH_TOKENIZER}"

echo "================ DR-Tulu local eval ================"
echo "agent_dir:        $AGENT_DIR"
echo "gpus detected:    $NUM_GPUS (browse agent: $USE_BROWSE_AGENT)"
echo "tasks:            $TASKS"
echo "num_examples:     $NUM_EXAMPLES"
echo "config_overrides: $CONFIG_OVERRIDES"
echo "output_dir:       $OUTPUT_DIR"
echo "==================================================="

# ---------------------------------------------------------------------------
# Service helpers
# ---------------------------------------------------------------------------
declare -a STARTED_PIDS=()

port_up() { curl -sf --max-time 3 "http://localhost:$1/v1/models" >/dev/null 2>&1; }
mcp_up()  { curl -s --max-time 3 -o /dev/null "http://localhost:$1/mcp" 2>/dev/null; }  # connects (any code) => up

start_vllm() {  # gpu_id, model, port, logfile, [served_name]
    local gpu="$1" model="$2" port="$3" log="$4" served="${5:-}"
    if port_up "$port"; then
        echo "    reusing vLLM already on :$port"
        return 0
    fi
    local extra=()
    [ -n "$served" ] && extra+=(--served-model-name "$served")
    echo ">>> Launching vLLM ($model) on GPU $gpu :$port${served:+ (served as '$served')}"
    CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$model" \
        --dtype auto --port "$port" --max-model-len "$MAX_MODEL_LEN" "${extra[@]}" \
        > "$log" 2>&1 &
    STARTED_PIDS+=($!)
}

cleanup() {
    if [ "$KEEP_SERVICES" = "true" ]; then
        echo ">>> KEEP_SERVICES=true; leaving services running."
        return
    fi
    if [ "${#STARTED_PIDS[@]}" -gt 0 ]; then
        echo ">>> Stopping services this script started: ${STARTED_PIDS[*]}"
        kill "${STARTED_PIDS[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

wait_until() {  # description, command..., max tries
    local desc="$1"; shift
    local i
    for ((i = 1; i <= SERVICE_WAIT_TRIES; i++)); do
        if "$@"; then echo "    $desc ready (~$((i * 10))s)"; return 0; fi
        sleep 10
    done
    echo "!!! $desc did not become ready"; return 1
}

# ---------------------------------------------------------------------------
# Launch services
# ---------------------------------------------------------------------------
start_vllm 0 "$SEARCH_MODEL" "$SEARCH_PORT" "$LOG_DIR/vllm_search.log" "$SEARCH_SERVED_NAME"
if [ "$USE_BROWSE_AGENT" = "true" ]; then
    start_vllm 1 "$BROWSE_MODEL" "$BROWSE_PORT" "$LOG_DIR/vllm_browse.log"
fi

if mcp_up "$MCP_PORT"; then
    echo "    reusing MCP backend already on :$MCP_PORT"
else
    echo ">>> Launching MCP backend on :$MCP_PORT"
    python -m dr_agent.mcp_backend.main --transport http --port "$MCP_PORT" \
        > "$LOG_DIR/mcp.log" 2>&1 &
    STARTED_PIDS+=($!)
fi

echo ">>> Waiting for services..."
wait_until "search vLLM :$SEARCH_PORT" port_up "$SEARCH_PORT" || { tail -n 30 "$LOG_DIR/vllm_search.log"; exit 1; }
if [ "$USE_BROWSE_AGENT" = "true" ]; then
    wait_until "browse vLLM :$BROWSE_PORT" port_up "$BROWSE_PORT" || { tail -n 30 "$LOG_DIR/vllm_browse.log"; exit 1; }
fi
wait_until "MCP backend :$MCP_PORT" mcp_up "$MCP_PORT" || { tail -n 30 "$LOG_DIR/mcp.log"; exit 1; }

# ---------------------------------------------------------------------------
# Run evaluations
# ---------------------------------------------------------------------------
declare -i failures=0
for task in $TASKS; do
    out="$RESULT_DIR/$task.jsonl"
    echo ""
    echo "########## [$task] generate-dataset ##########"
    python workflows/auto_search_sft.py generate-dataset "$task" \
        --num-examples "$NUM_EXAMPLES" \
        --max-concurrent "$MAX_CONCURRENT" \
        --batch-size "$MAX_CONCURRENT" \
        --use-cache \
        --config "$CONFIG" \
        --config-overrides "$CONFIG_OVERRIDES" \
        --output "$out"
    gen_rc=$?
    # Gate scoring on the OUTPUT, not the exit code: generate-dataset writes its
    # predictions and then sometimes segfaults during interpreter/native-lib
    # teardown (harmless, results already on disk). Only skip if no predictions.
    if [ ! -s "$out" ]; then
        echo "!!! generation produced no output for $task (rc=$gen_rc); skipping scoring"
        failures+=1; continue
    fi
    [ $gen_rc -ne 0 ] && echo "    note: generate-dataset exited rc=$gen_rc but wrote $out (likely a benign shutdown segfault); scoring anyway"

    echo "########## [$task] evaluate ##########"
    python scripts/evaluate.py "$task" "$out" || { echo "!!! scoring failed for $task"; failures+=1; }
done

# Aggregate into metrics.json (same format the Beaker job emits).
echo ""
echo ">>> Writing metrics.json"
python "$AGENT_DIR/beaker/aggregate_metrics.py" "$RESULT_DIR" "$OUTPUT_DIR/metrics.json" \
    || echo "!!! metrics aggregation failed"

echo ""
echo "================ Summary ================"
for f in "$RESULT_DIR"/*_eval_results.json; do
    [ -f "$f" ] || continue
    score=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('score'))" "$f" 2>/dev/null)
    echo "  $(basename "$f" _eval_results.json): score=$score"
done
echo "  failures:     $failures"
echo "  results:      $RESULT_DIR"
echo "  metrics.json: $OUTPUT_DIR/metrics.json"
echo "  logs:         $LOG_DIR"
echo "========================================"

exit $failures
