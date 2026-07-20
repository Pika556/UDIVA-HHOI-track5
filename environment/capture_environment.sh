#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/captured"
mkdir -p "${OUT_DIR}"

python --version > "${OUT_DIR}/python_version.txt"
# Remove local editable-package paths and the Conda prefix before sharing.
python -m pip freeze | sed -E 's| @ file://.*$||' > "${OUT_DIR}/pip_freeze.txt"
conda env export --no-builds | sed '/^prefix:/d' > "${OUT_DIR}/conda_environment.yml"
# Capture only reproducibility-relevant GPU properties, not process details.
nvidia-smi --query-gpu=name,driver_version,cuda_version,memory.total \
  --format=csv,noheader > "${OUT_DIR}/gpu_info.txt" || true

cat > "${OUT_DIR}/README.txt" <<'EOF'
Generated on the original inference server. These files record the environment
used for code verification. Local Conda prefixes, editable-package paths and
GPU process details are deliberately excluded.
EOF

echo "Wrote environment capture to ${OUT_DIR}"
