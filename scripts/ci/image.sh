#!/usr/bin/env bash
# Start the image with nothing that it should not need: no privileges, no network, a read-only disk and 2 GB.
set -euo pipefail

image=${1:-quantlab}
if [[ $(docker run --rm --entrypoint id "$image" -u) == 0 ]]; then
  echo "error: the image runs as root" >&2
  exit 1
fi
docker run --rm --name quantlab-check --read-only --tmpfs /tmp:size=256m --memory 2g --memory-swap 2g --network none \
  --cap-drop ALL --security-opt no-new-privileges "$image" demo
