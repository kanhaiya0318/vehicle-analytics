#!/bin/bash
# Usage: ./run.sh <script-inside-project>   e.g. ./run.sh run_app.sh
docker run --rm --gpus all --network host \
  --env-file .env \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /usr/lib/wsl/lib/libnvcuvid.so.1:/usr/lib/x86_64-linux-gnu/libnvcuvid.so.1:ro \
  -v /usr/lib/wsl/lib/libnvidia-encode.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-encode.so.1:ro \
  -v "$PWD":/workspace \
  vehicle-ds \
  bash /workspace/"$1"


