#!/usr/bin/env bash
# Reproduce spike day 2 measurements (plan section 8, day 2).
#
# Requirements: Python 3.10+ with fastpipo installed (pip install -e .), and
# `pip install -r requirements-bench.txt`.
# Environment variables:
#   PYTHON        Python interpreter (default: python)
#   VISDRONE_DIR  VisDrone2019-DET-val directory containing images/
#   VD_MODEL      VisDrone-fine-tuned weights (AGPL-3.0, used only to run timing, never committed;
#                 https://huggingface.co/dronefreak/visdrone-yolo26n/resolve/main/best.pt)
#   GPU           GPU index (default: 0)
#   WORK_DIR      Mosaics and captured raw outputs (default: /tmp/fastpipo-day2)
#   MOSAIC_DIR    Where step 0 mosaics are found or built (default: $WORK_DIR)
#
# Levels 1 and 2 are CPU-bound: run on a quiet machine and note the load average in the README.
set -euo pipefail

PYTHON="${PYTHON:-python}"
VISDRONE_DIR="${VISDRONE_DIR:?set VISDRONE_DIR to the VisDrone2019-DET-val directory}"
VD_MODEL="${VD_MODEL:?set VD_MODEL to the VisDrone-fine-tuned weights}"
GPU="${GPU:-0}"
WORK_DIR="${WORK_DIR:-/tmp/fastpipo-day2}"
MOSAIC_DIR="${MOSAIC_DIR:-$WORK_DIR}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../results/spike_day2"
IMG="$VISDRONE_DIR/images"
mkdir -p "$OUT" "$WORK_DIR" "$MOSAIC_DIR"
export CUDA_VISIBLE_DEVICES="$GPU"

# Same images and mosaics as step 0 (see run_step0.sh).
DENSEST="$IMG/0000295_02000_d_0000031.jpg"
FULLHD="$IMG/0000129_02411_d_0000138.jpg"
MEDIAN="$IMG/0000333_02157_d_0000012.jpg"
DENSE16=(
  0000295_02000_d_0000031 0000295_02400_d_0000033 0000295_01800_d_0000030 0000295_01000_d_0000026
  0000291_03201_d_0000884 0000295_01200_d_0000027 0000295_01400_d_0000028 0000295_02900_d_0000034
  0000291_01201_d_0000874 0000291_05201_d_0000893 0000295_02200_d_0000032 0000295_00600_d_0000024
  0000291_03801_d_0000887 0000291_03401_d_0000885 0000296_01001_d_0000040 0000291_00001_d_0000868
)
PATHS=(); for n in "${DENSE16[@]}"; do PATHS+=("$IMG/$n.jpg"); done
MOSAIC2="$MOSAIC_DIR/visdrone_mosaic_2x2.jpg"
MOSAIC4="$MOSAIC_DIR/visdrone_mosaic_4x4.jpg"
[ -f "$MOSAIC2" ] || "$PYTHON" "$HERE/make_mosaic.py" --rows 2 --cols 2 --out "$MOSAIC2" "${PATHS[@]:0:4}"
[ -f "$MOSAIC4" ] || "$PYTHON" "$HERE/make_mosaic.py" --rows 4 --cols 4 --out "$MOSAIC4" "${PATHS[@]}"
ALL=("$DENSEST" "$MOSAIC2" "$MEDIAN" "$FULLHD" "$MOSAIC4")  # gate images first

echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)"

# 1. Equivalence of the array-native path with SAHI on every image (exits non-zero on a mismatch).
"$PYTHON" "$HERE/array_native_sliced.py" --model "$VD_MODEL" --image-size 640 --conf 0.1 --batch-size 8 \
  --check "${ALL[@]}" --out "$OUT/equivalence.json" > /dev/null

# 2. Raw outputs for the `real` sets, then levels 1 and 2.
"$PYTHON" "$HERE/capture_raw.py" --model "$VD_MODEL" --out-dir "$WORK_DIR" --images "${ALL[@]}"
"$PYTHON" "$HERE/bench_postprocess.py" --work-dir "$WORK_DIR" --out "$OUT/level12.json"

# 3. Level 3: gate config (imgsz 640, batch 8, conf 0.1) and context config (imgsz 1280, batch 1, conf 0.25).
"$PYTHON" "$HERE/bench_end_to_end.py" --model "$VD_MODEL" --image-size 640 --batch-size 8 --conf 0.1 --gate \
  --images "${ALL[@]}" --out "$OUT/level3_img640_bs8_conf0.1.json"
"$PYTHON" "$HERE/bench_end_to_end.py" --model "$VD_MODEL" --image-size 1280 --batch-size 1 --conf 0.25 \
  --images "$DENSEST" "$MOSAIC2" --out "$OUT/level3_img1280_bs1_conf0.25.json"

# 4. Stage breakdown of the array-native path (gate images).
"$PYTHON" "$HERE/array_native_sliced.py" --model "$VD_MODEL" --image-size 640 --conf 0.1 --batch-size 8 \
  --breakdown "$DENSEST" "$MOSAIC2" --out "$OUT/array_native_breakdown.json" > /dev/null

# 5. supervision InferenceSlicer.
"$PYTHON" "$HERE/bench_supervision.py" --model "$VD_MODEL" --image-size 640 --conf 0.1 \
  --images "$DENSEST" "$MOSAIC2" --out "$OUT/supervision.json"

echo "load average at end: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "results in $OUT"
