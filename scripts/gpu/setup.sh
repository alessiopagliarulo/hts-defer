#!/usr/bin/env bash
# One-time setup on the AWS "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)".
# torch from the lockfile is built for CUDA 13, so the NVIDIA driver must be >= 580.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --extra train --extra embed
nvidia-smi
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available (driver too old?)'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
