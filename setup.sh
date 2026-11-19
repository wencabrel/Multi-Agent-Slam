#!/usr/bin/env bash
# Environment setup per GUIDELINE.md §2. Does not run automatically from any
# other script — Ken runs this manually and confirms each CHECK before moving on.
set -euo pipefail

ENV_NAME="super4d"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda first (GUIDELINE.md §2.1)." >&2
  exit 1
fi

conda create -n "$ENV_NAME" python=3.10 -y
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
conda install -c conda-forge cmake=3.27 ninja=1.11 -y

pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118

python -c "import torch; assert torch.cuda.is_available() and torch.version.cuda == '11.8', 'CUDA 11.8 check failed'; print('CUDA check OK')"

pip install -r requirements.txt

echo "Core env ready. Monocular prior models (DepthAnythingV2, Metric3D v2, MaskFormerV2) and the"
echo "CUDA rasterizer are deferred to Phase 3 / after extracted/upstream/duag-slam is cloned — see"
echo "GUIDELINE.md §2.5-2.6. Run those steps manually once that repo is present."
