# Global context: PowerShell helper that executes any Python/CLI command inside the
# WSL2 Ubuntu GPU environment (with CUDA sm_120, HF_HOME=/mnt/d/AI/shared/huggingface,
# and CHECKPOINT_ROOT=/mnt/d/AI/training-llms-for-math/checkpoints).
# Usage: .\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main --help"

param(
    [Parameter(Mandatory = $true)]
    [string]$Command
)

$ErrorActionPreference = "Stop"

# Build the bash command exporting shared storage paths and prepending the ext4 WSL .venv bin.
$wslScript = @"
set -euo pipefail
export HF_HOME=/mnt/d/AI/shared/huggingface
export HF_DATASETS_CACHE=/mnt/d/AI/shared/huggingface/datasets
export HF_HUB_CACHE=/mnt/d/AI/shared/huggingface/hub
export CHECKPOINT_ROOT=/mnt/d/AI/training-llms-for-math/checkpoints
export UV_PROJECT_ENVIRONMENT=/home/burny/projects/training-llms-for-math/.venv
export PATH="/home/burny/projects/training-llms-for-math/.venv/bin:\$PATH"
cd /mnt/c/Users/Happy/Documents/projects/training-llms-for-math
$Command
"@

# Execute inside the Ubuntu WSL2 distribution and propagate its exit code cleanly.
wsl -d Ubuntu -- bash -lc $wslScript
exit $LASTEXITCODE
