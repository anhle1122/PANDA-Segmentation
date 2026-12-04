#!/usr/bin/env bash
# Wider Normal-closing sweep. Radius is locked on Train, applied once to Test.
# Official score remains radius 0. CPU only.
#   sbatch --export=ALL,MODEL=r3 scripts/slurm_aggc_normal_closing_wide.sh
# MODEL: r3 | r2 | ep57 | locked
# locked Subset3 Train is excluded while that GPU eval is still writing maps.
#SBATCH --job-name=normal_close
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH -o /common/omarmlab/members/anh/panda_project/outputs/logs/normal_close_%x_%j.out
#SBATCH -e /common/omarmlab/members/anh/panda_project/outputs/logs/normal_close_%x_%j.err

set -euo pipefail
export PANDA_PROJECT="${PANDA_PROJECT:-/common/omarmlab/members/anh/panda_project}"
cd "${PANDA_PROJECT}"
module load miniconda3/23.11.0-2
source /apps/miniconda/23.11.0-2/etc/profile.d/conda.sh
conda activate wsi_seg

BASE="${PANDA_PROJECT}/outputs/evaluation/aggc2022"
OUTDIR="${BASE}/normal_closing"
mkdir -p "${OUTDIR}" "${PANDA_PROJECT}/outputs/logs"
RADII="${RADII:-0,1,2,3,5,8,12,16,24,32,48,64,96}"
MODEL="${MODEL:?set MODEL=r3|r2|ep57|locked}"

case "${MODEL}" in
  r3)
    TRAIN="${BASE}/zs_r3ep6_s12_train_maps_raw/Subset1_Train/argmax_maps ${BASE}/zs_r3ep6_s12_train_maps_raw/Subset2_Train/argmax_maps ${BASE}/zs_r3ep6_s3_train_maps_raw/Subset3_Train/argmax_maps"
    TEST="${BASE}/zs_r3ep6_s12_test_maps_raw/Subset1_Test/argmax_maps ${BASE}/zs_r3ep6_s12_test_maps_raw/Subset2_Test/argmax_maps ${BASE}/zs_r3ep6_s3_test_maps_raw/Subset3_Test/argmax_maps"
    OUT="${OUTDIR}/zs_r3ep6_closing_wide.json"
    ;;
  r2)
    TRAIN="${BASE}/ep14_origmask_s12_train_perslide_raw/Subset1_Train/argmax_maps ${BASE}/ep14_origmask_s12_train_perslide_raw/Subset2_Train/argmax_maps ${BASE}/ep14_origmask_s3_train_perslide_raw/Subset3_Train/argmax_maps"
    TEST="${BASE}/ep14_origmask_s12_test_perslide_raw/Subset1_Test/argmax_maps ${BASE}/ep14_origmask_s12_test_perslide_raw/Subset2_Test/argmax_maps ${BASE}/ep14_origmask_s3_test_perslide_raw/Subset3_Test/argmax_maps"
    OUT="${OUTDIR}/r2_ep14_closing_wide.json"
    ;;
  ep57)
    TRAIN="${BASE}/grouped_soft01_ep57_s12_train_perslide_raw/Subset1_Train/argmax_maps ${BASE}/grouped_soft01_ep57_s12_train_perslide_raw/Subset2_Train/argmax_maps ${BASE}/grouped_soft01_ep57_s3_train_perslide_raw/Subset3_Train/argmax_maps"
    TEST="${BASE}/grouped_soft01_ep57_s12_test_perslide_raw/Subset1_Test/argmax_maps ${BASE}/grouped_soft01_ep57_s12_test_perslide_raw/Subset2_Test/argmax_maps ${BASE}/grouped_soft01_ep57_s3_test_perslide_raw/Subset3_Test/argmax_maps"
    OUT="${OUTDIR}/ep57_closing_wide.json"
    ;;
  locked)
    # Subset3 Train maps are incomplete while 6874564 is writing them.
    TRAIN="${BASE}/locked_ep14_s12_train_maps_raw/Subset1_Train/argmax_maps ${BASE}/locked_ep14_s12_train_maps_raw/Subset2_Train/argmax_maps"
    TEST="${BASE}/locked_ep14_s12_test_maps_raw/Subset1_Test/argmax_maps ${BASE}/locked_ep14_s12_test_maps_raw/Subset2_Test/argmax_maps ${BASE}/locked_ep14_s3_test_maps_raw/Subset3_Test/argmax_maps"
    OUT="${OUTDIR}/locked_ep14_closing_wide_noS3train.json"
    ;;
  *)
    echo "unknown MODEL=${MODEL}" >&2
    exit 1
    ;;
esac

APPLY=()
if [[ -n "${APPLY_RADIUS:-}" ]]; then
  APPLY=(--apply-radius "${APPLY_RADIUS}")
  OUT="${OUT%.json}_r${APPLY_RADIUS}.json"
fi
echo "=== $(date) | Normal closing wide | MODEL=${MODEL} radii=${RADII} apply=${APPLY_RADIUS:-sweep} ==="
python -u "${PANDA_PROJECT}/scripts/aggc_normal_closing_postproc.py" \
  --train-maps ${TRAIN} \
  --test-maps ${TEST} \
  --radii "${RADII}" \
  "${APPLY[@]}" \
  --out "${OUT}"
echo "=== OK $(date) | ${OUT} ==="
