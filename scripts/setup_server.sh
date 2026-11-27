#!/usr/bin/env bash
# Linux + CUDA installation. --existing-env reuses the active PyTorch environment.
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--existing-env" ) ]]; then
    echo "Usage: bash scripts/setup_server.sh [--existing-env]" >&2
    exit 2
fi
if [[ "${1:-}" != "--existing-env" ]]; then
    RRS_ENV_NAME=${RRS_ENV_NAME:-mrenet}
    TORCH_CUDA=${TORCH_CUDA:-cu128}
    conda create -y -n "$RRS_ENV_NAME" python=3.12
    eval "$(conda shell.bash hook)"
    conda activate "$RRS_ENV_NAME"
    python -m pip install torch==2.8.0 torchvision==0.23.0 \
        --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
fi

python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"
python -m pip install -r requirements.txt
bash scripts/build_groundingdino.sh
bash scripts/download_weights.sh
echo "Environment setup completed. MCPE uses native PyTorch selective scanning."
