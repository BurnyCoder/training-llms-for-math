#!/usr/bin/env bash
# Global context: Bootstraps the WSL2 Ubuntu GPU Python environment on fast Linux ext4
# (/home/burny/projects/training-llms-for-math/.venv) while executing directly inside the
# shared Windows git workspace (/mnt/c/Users/Happy/Documents/projects/training-llms-for-math).
# This avoids 9P filesystem slowdown for Python imports and preserves C: drive space.

set -euo pipefail

# Locate the repository root regardless of the caller's working directory.
REPO_DIR="/mnt/c/Users/Happy/Documents/projects/training-llms-for-math"
# Keep heavy CUDA 12.8+ PyTorch wheels on fast ext4 storage inside WSL2 home.
WSL_VENV_DIR="${WSL_VENV_DIR:-/home/burny/projects/training-llms-for-math/.venv}"
# Route all Hugging Face caches and model checkpoints to D:\AI via WSL mount /mnt/d/AI.
export HF_HOME="${WSL_HF_HOME:-/mnt/d/AI/shared/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_CACHE="${HF_HOME}/hub"
export CHECKPOINT_ROOT="${WSL_CHECKPOINT_ROOT:-/mnt/d/AI/training-llms-for-math/checkpoints}"
export UV_PROJECT_ENVIRONMENT="${WSL_VENV_DIR}"
export UV_CACHE_DIR="/home/burny/.cache/uv"
export UV_LINK_MODE="copy"

# Create target ext4 and shared D:\AI directories idempotently.
mkdir -p "$(dirname "${WSL_VENV_DIR}")" "${HF_HOME}" "${CHECKPOINT_ROOT}"

cd "${REPO_DIR}"
echo "[setup_wsl_env] Syncing uv environment (core + gpu + dev) into ${WSL_VENV_DIR}..."
uv sync --python 3.12 --extra gpu --group dev

echo "[setup_wsl_env] Verifying Blackwell sm_120 CUDA execution and TRL/PEFT/math-verify imports..."
"${WSL_VENV_DIR}/bin/python" - <<'PY'
import torch
import transformers
import trl
import peft
import bitsandbytes
import math_verify
import reasoning_gym

print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is not visible inside WSL2!"
print("device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
print("arch_list:", torch.cuda.get_arch_list())
# Execute a real bf16 matrix multiply on GPU to prove sm_120 kernels work end-to-end.
x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
y = x @ x.T
torch.cuda.synchronize()
print("bf16 matmul checksum:", float(y.sum().item()))
print("transformers:", transformers.__version__, "trl:", trl.__version__, "peft:", peft.__version__)
print("bitsandbytes:", bitsandbytes.__version__, "reasoning_gym:", getattr(reasoning_gym, "__version__", "ok"))
from trl import GRPOConfig
cfg = GRPOConfig(output_dir="/tmp/trl_check", loss_type="dr_grpo", scale_rewards="none", epsilon_high=0.28, mask_truncated_completions=True)
print("GRPOConfig verified:", cfg.loss_type, cfg.scale_rewards, cfg.epsilon_high, cfg.mask_truncated_completions)
PY
echo "[setup_wsl_env] WSL2 Blackwell GPU environment verified successfully."
