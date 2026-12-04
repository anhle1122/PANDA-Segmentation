#!/usr/bin/env bash
# PANDA val ISUP diagnostic for one checkpoint. 1× L40S.
# Counts cancer painted on the benign (metadata ISUP 0) val slides.
#   sbatch --export=ALL,CKPT=...,OUT=... scripts/slurm_panda_val_isup_one.sh
#SBATCH --job-name=panda_val_isup
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH -o /common/omarmlab/members/anh/panda_project/outputs/logs/panda_val_isup_%j.out
#SBATCH -e /common/omarmlab/members/anh/panda_project/outputs/logs/panda_val_isup_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=esplhpc-cp087,esplhpc-cp088

set -euo pipefail
export PANDA_PROJECT="${PANDA_PROJECT:-/common/omarmlab/members/anh/panda_project}"
cd "${PANDA_PROJECT}"
mkdir -p "${PANDA_PROJECT}/outputs/logs" "$(dirname "${OUT:?set OUT}")"
source .env.hpc 2>/dev/null || true
module load miniconda3/23.11.0-2
source /apps/miniconda/23.11.0-2/etc/profile.d/conda.sh
conda activate wsi_seg
export PYTHONPATH="${PANDA_PROJECT}/src:${PANDA_PROJECT}/vendor/TRIDENT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export TORCH_CUDNN_ENABLED=0
CKPT="${CKPT:?set CKPT}"
if nvidia-smi -L 2>/dev/null | grep -qi 'H200'; then
  echo "ERROR: PANDA val ISUP must use L40S"
  exit 1
fi
echo "=== $(date) | PANDA val ISUP | ${CKPT} ==="
python -u "${PANDA_PROJECT}/src/isup_diagnostic.py" \
  --checkpoint "${CKPT}" \
  --split "${PANDA_PROJECT}/outputs/splits/panda_val.csv" \
  --metadata "${PANDA_PROJECT}/data/train.csv" \
  --out "${OUT}" \
  --mode raw \
  --arch uni2_upernet \
  --batch-size 8 \
  --num-workers 4 \
  --amp \
  --amp-dtype bfloat16 \
  --min-area-pct 0.0 \
  --allow-missing-h5
echo "=== OK $(date) | ${OUT} ==="
