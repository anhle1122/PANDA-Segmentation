#!/usr/bin/env bash
# PANDA+ leak-split per-slide Dice for one checkpoint. 1× L40S.
#   sbatch --export=ALL,CKPT=...,OUT_DIR=... scripts/slurm_panda_plus_leak_one.sh
#SBATCH --job-name=pp_leak
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH -o /common/omarmlab/members/anh/panda_project/outputs/logs/pp_leak_%j.out
#SBATCH -e /common/omarmlab/members/anh/panda_project/outputs/logs/pp_leak_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=esplhpc-cp087,esplhpc-cp088

set -euo pipefail
export PANDA_PROJECT="${PANDA_PROJECT:-/common/omarmlab/members/anh/panda_project}"
cd "${PANDA_PROJECT}"
mkdir -p "${PANDA_PROJECT}/outputs/logs"
source .env.hpc 2>/dev/null || true
module load miniconda3/23.11.0-2
source /apps/miniconda/23.11.0-2/etc/profile.d/conda.sh
conda activate wsi_seg
export PYTHONPATH="${PANDA_PROJECT}/src:${PANDA_PROJECT}/vendor/TRIDENT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export TORCH_CUDNN_ENABLED=0
CKPT="${CKPT:?set CKPT}"
OUT_DIR="${OUT_DIR:?set OUT_DIR}"
mkdir -p "${OUT_DIR}"
if nvidia-smi -L 2>/dev/null | grep -qi 'H200'; then
  echo "ERROR: PANDA+ leak split must use L40S"
  exit 1
fi
echo "=== $(date) | PANDA+ leak split | ${CKPT} ==="
python -u "${PANDA_PROJECT}/src/evaluate_panda_plus_leak_split.py" \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --batch-size 4 \
  --num-workers 4 \
  --amp
echo "=== OK $(date) | ${OUT_DIR} ==="
