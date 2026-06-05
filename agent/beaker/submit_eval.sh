#!/bin/bash
# Launch the DR-Tulu eval job on Beaker.
#
# All configuration lives in beaker/eval_job.yaml — edit that file (tasks,
# num_examples, cluster, image, secrets, ...) and run this script. This is just
# a thin wrapper around `beaker experiment create`.
#
#   ./beaker/submit_eval.sh
#   ./beaker/submit_eval.sh path/to/other_spec.yaml         # use a different spec
#   WORKSPACE=ai2/foo ./beaker/submit_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEC="${1:-$SCRIPT_DIR/eval_job.yaml}"
WORKSPACE="${WORKSPACE:-ai2/general-tool-use}"

echo "==> Creating experiment from $SPEC (workspace: $WORKSPACE)"
beaker experiment create "$SPEC" --workspace "$WORKSPACE"
