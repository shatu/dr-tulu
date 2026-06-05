#!/bin/bash
# Build the DR-Tulu eval image and push it to Beaker.
#
#   ./beaker/build_image.sh
#   IMAGE_NAME=dr-tulu-eval WORKSPACE=ai2/general-tool-use ./beaker/build_image.sh
#
# Produces two Beaker images:
#   <user>/<IMAGE_NAME>-latest      (moving tag, recreated each build)
#   <user>/<IMAGE_NAME>-<githash>   (immutable, for reproducibility)
set -euo pipefail

WORKSPACE="${WORKSPACE:-ai2/general-tool-use}"
IMAGE_NAME="${IMAGE_NAME:-dr-tulu-eval}"
UPDATE_LATEST="${UPDATE_LATEST:-true}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$AGENT_DIR"

BEAKER_USER=$(beaker account whoami 2>/dev/null | awk 'NR==2 {print $2}') || {
    echo "❌ Could not determine Beaker user. Run 'beaker account whoami'." >&2
    exit 1
}
git_hash=$(git rev-parse --short=6 HEAD 2>/dev/null || echo "nogit")

echo "==> Building ${IMAGE_NAME} (context: ${AGENT_DIR}, git ${git_hash})"
docker buildx build --platform=linux/amd64 --load \
    -f Dockerfile.eval -t "${IMAGE_NAME}" .

if [ "$UPDATE_LATEST" = "true" ]; then
    beaker image delete "${BEAKER_USER}/${IMAGE_NAME}-latest" 2>/dev/null || true
    beaker image create "${IMAGE_NAME}" \
        -n "${IMAGE_NAME}-latest" \
        -w "${WORKSPACE}" \
        --description "DR-Tulu eval image @ ${git_hash}"
fi

beaker image delete "${BEAKER_USER}/${IMAGE_NAME}-${git_hash}" 2>/dev/null || true
beaker image create "${IMAGE_NAME}" \
    -n "${IMAGE_NAME}-${git_hash}" \
    -w "${WORKSPACE}"

echo "==> Pushed:"
echo "      ${BEAKER_USER}/${IMAGE_NAME}-latest"
echo "      ${BEAKER_USER}/${IMAGE_NAME}-${git_hash}"
