#!/bin/bash
# In-container orchestrator for DR-Tulu agent evaluation on Beaker.
#
# Brings up the three services the eval needs, waits until they are healthy,
# then runs `generate-dataset` (predictions) + `evaluate.py` (scoring) for each
# requested benchmark, writing everything under $OUTPUT_DIR (= the Beaker
# result dataset).
#
#   GPU 0  -> vLLM search agent   (DR-Tulu-8B)  :30001
#   GPU 1  -> vLLM browse agent   (Qwen3-8B)    :30002
#   (CPU)  -> MCP tool backend                  :8000
#
# All knobs are read from the environment (set by the Beaker spec's envVars),
# with the defaults below matching the README's "full run" recipe.

set -uo pipefail

# ---------------------------------------------------------------------------
# Configuration (override via Beaker envVars)
# ---------------------------------------------------------------------------
TASKS="${TASKS:-simpleqa}"                       # space-separated benchmark list
NUM_EXAMPLES="${NUM_EXAMPLES:-final_run}"        # 'final_run' or an integer
MAX_CONCURRENT="${MAX_CONCURRENT:-20}"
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
CONFIG_OVERRIDES="${CONFIG_OVERRIDES:-use_browse_agent=true,search_agent_max_tool_calls=10,browse_tool_name=jina}"
# Point the client at the served name (NOT the path), and load the tokenizer from
# SEARCH_TOKENIZER (a path is fine for the HF tokenizer loader). Appended last so
# they win over any earlier values.
CONFIG_OVERRIDES="${CONFIG_OVERRIDES},search_agent_model_name=${SEARCH_SERVED_NAME},search_agent_tokenizer_name=${SEARCH_TOKENIZER}"
OUTPUT_DIR="${OUTPUT_DIR:-/output}"
SERVICE_WAIT_TRIES="${SERVICE_WAIT_TRIES:-180}"  # x10s = up to 30 min for model load

AGENT_DIR="/stage/agent"
RESULT_DIR="${OUTPUT_DIR}/eval_output"
LOG_DIR="${OUTPUT_DIR}/logs"

cd "$AGENT_DIR"
# The image puts the venv on PATH already; activate defensively in case it isn't.
[ -f .venv/bin/activate ] && source .venv/bin/activate

mkdir -p "$RESULT_DIR" "$LOG_DIR"

echo "================ DR-Tulu eval run ================"
echo "tasks:           $TASKS"
echo "num_examples:    $NUM_EXAMPLES"
echo "search_model:    $SEARCH_MODEL"
echo "browse_model:    $BROWSE_MODEL"
echo "config:          $CONFIG"
echo "config_overrides:$CONFIG_OVERRIDES"
echo "output_dir:      $OUTPUT_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
echo "================================================="

# ---------------------------------------------------------------------------
# Launch services
# ---------------------------------------------------------------------------
echo ">>> Launching search vLLM ($SEARCH_MODEL) on GPU 0 :30001 (served as '$SEARCH_SERVED_NAME')"
CUDA_VISIBLE_DEVICES=0 vllm serve "$SEARCH_MODEL" \
    --dtype auto --port 30001 --max-model-len "$MAX_MODEL_LEN" \
    --served-model-name "$SEARCH_SERVED_NAME" \
    > "$LOG_DIR/vllm_search.log" 2>&1 &
SEARCH_PID=$!

echo ">>> Launching browse vLLM ($BROWSE_MODEL) on GPU 1 :30002"
CUDA_VISIBLE_DEVICES=1 vllm serve "$BROWSE_MODEL" \
    --dtype auto --port 30002 --max-model-len "$MAX_MODEL_LEN" \
    > "$LOG_DIR/vllm_browse.log" 2>&1 &
BROWSE_PID=$!

echo ">>> Launching MCP backend on :8000"
python -m dr_agent.mcp_backend.main --transport http --port 8000 \
    > "$LOG_DIR/mcp.log" 2>&1 &
MCP_PID=$!

cleanup() {
    echo ">>> Shutting down services"
    kill "$SEARCH_PID" "$BROWSE_PID" "$MCP_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# Wait for readiness
# ---------------------------------------------------------------------------
wait_for_http() {  # url, name, pid, logfile
    local url="$1" name="$2" pid="$3" logfile="$4" i
    for ((i = 1; i <= SERVICE_WAIT_TRIES; i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "!!! $name process died before becoming ready; tail of its log:"
            tail -n 40 "$logfile" 2>/dev/null || true
            return 1
        fi
        if curl -sf --max-time 5 "$url" >/dev/null 2>&1; then
            echo "    $name ready (after ~$((i * 10))s)"
            return 0
        fi
        sleep 10
    done
    echo "!!! $name did not become ready in time"
    return 1
}

wait_for_mcp() {  # the /mcp endpoint rejects plain GETs, so wait on the log line
    local i
    for ((i = 1; i <= SERVICE_WAIT_TRIES; i++)); do
        kill -0 "$MCP_PID" 2>/dev/null || { echo "!!! MCP died"; tail -n 40 "$LOG_DIR/mcp.log"; return 1; }
        if grep -q "Application startup complete" "$LOG_DIR/mcp.log" 2>/dev/null; then
            echo "    MCP backend ready (after ~$((i * 10))s)"
            return 0
        fi
        sleep 10
    done
    echo "!!! MCP backend did not become ready in time"; return 1
}

echo ">>> Waiting for services..."
wait_for_http "http://localhost:30001/v1/models" "search_vllm" "$SEARCH_PID" "$LOG_DIR/vllm_search.log" || exit 1
wait_for_http "http://localhost:30002/v1/models" "browse_vllm" "$BROWSE_PID" "$LOG_DIR/vllm_browse.log" || exit 1
wait_for_mcp || exit 1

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
        failures+=1
        continue
    fi
    if [ $gen_rc -ne 0 ]; then
        echo "    note: generate-dataset exited rc=$gen_rc but wrote $out (likely a benign shutdown segfault); scoring anyway"
    fi

    echo "########## [$task] evaluate ##########"
    python scripts/evaluate.py "$task" "$out"
    if [ $? -ne 0 ]; then
        echo "!!! scoring failed for $task"
        failures+=1
    fi
done

# Aggregate into /output/metrics.json so the Beaker UI renders the scores.
echo ""
echo ">>> Writing metrics.json for the Beaker UI"
python "$AGENT_DIR/beaker/aggregate_metrics.py" "$RESULT_DIR" "$OUTPUT_DIR/metrics.json" \
    || echo "!!! metrics aggregation failed"

echo ""
echo "================ Summary ================"
for f in "$RESULT_DIR"/*_eval_results.json; do
    [ -f "$f" ] || continue
    score=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('score'))" "$f" 2>/dev/null)
    echo "  $(basename "$f" _eval_results.json): score=$score"
done
echo "  failures: $failures"
echo "  results under: $RESULT_DIR"
echo "  metrics.json:  $OUTPUT_DIR/metrics.json"
echo "========================================"

exit $failures
