#!/usr/bin/env bash
# Reproduce spike step 0 measurements (plan section 8, step 0).
#
# Requirements: Python 3.10+ with sahi==0.14.1, ultralytics, numba, torch, torchvision, pillow.
# Environment variables:
#   PYTHON        Python interpreter (default: python)
#   VISDRONE_DIR  VisDrone2019-DET-val directory containing images/
#                 (download: https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip)
#   COCO_MODEL    COCO-pretrained weights (default: yolo26n.pt, downloaded automatically)
#   VD_MODEL      VisDrone-fine-tuned weights (default: visdrone-yolo26n.pt; download
#                 https://huggingface.co/dronefreak/visdrone-yolo26n/resolve/main/best.pt, AGPL-3.0,
#                 used only to run timing, never committed)
#   GPU           GPU index for the GPU runs (default: 0)
#   WORK_DIR      Where mosaics are written (default: /tmp/fastpipo-step0)
set -euo pipefail

PYTHON="${PYTHON:-python}"
VISDRONE_DIR="${VISDRONE_DIR:?set VISDRONE_DIR to the VisDrone2019-DET-val directory}"
COCO_MODEL="${COCO_MODEL:-yolo26n.pt}"
VD_MODEL="${VD_MODEL:-visdrone-yolo26n.pt}"
GPU="${GPU:-0}"
WORK_DIR="${WORK_DIR:-/tmp/fastpipo-step0}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../results/step0"
SCRIPT="$HERE/step0_end_to_end.py"
IMG="$VISDRONE_DIR/images"

# Densest 1360x765 image (341 annotated objects), densest 1920x1080 image (190),
# and the median-density image (68) of VisDrone2019-DET-val.
IMAGES=(
  "$IMG/0000295_02000_d_0000031.jpg"
  "$IMG/0000129_02411_d_0000138.jpg"
  "$IMG/0000333_02157_d_0000012.jpg"
)

# The 16 densest 1360x765 images, densest first. The first 4 form the 2x2 mosaic
# (2720x1530, 1,247 annotated objects); all 16 form the 4x4 mosaic (5440x3060, 3,717).
DENSE16=(
  0000295_02000_d_0000031 0000295_02400_d_0000033 0000295_01800_d_0000030 0000295_01000_d_0000026
  0000291_03201_d_0000884 0000295_01200_d_0000027 0000295_01400_d_0000028 0000295_02900_d_0000034
  0000291_01201_d_0000874 0000291_05201_d_0000893 0000295_02200_d_0000032 0000295_00600_d_0000024
  0000291_03801_d_0000887 0000291_03401_d_0000885 0000296_01001_d_0000040 0000291_00001_d_0000868
)
DENSE16_PATHS=()
for name in "${DENSE16[@]}"; do DENSE16_PATHS+=("$IMG/$name.jpg"); done

MOSAIC2="$WORK_DIR/visdrone_mosaic_2x2.jpg"
MOSAIC4="$WORK_DIR/visdrone_mosaic_4x4.jpg"
"$PYTHON" "$HERE/make_mosaic.py" --rows 2 --cols 2 --out "$MOSAIC2" "${DENSE16_PATHS[@]:0:4}"
"$PYTHON" "$HERE/make_mosaic.py" --rows 4 --cols 4 --out "$MOSAIC4" "${DENSE16_PATHS[@]}"

run_gpu() {  # model tag extra-args...
  local model="$1" tag="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$SCRIPT" --model "$model" --device cuda:0 "$@" --out "$OUT/$tag.json"
}

run_cpu() {  # model tag extra-args...
  # GPU hidden so SAHI's auto backend resolves as it would for a CPU-only user.
  local model="$1" tag="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="" "$PYTHON" "$SCRIPT" --model "$model" --device cpu --cpu-threads 8 "$@" --out "$OUT/$tag.json"
}

# Run 1: COCO-pretrained model, original three images.
run_gpu "$COCO_MODEL" visdrone_yolo26n_gpu --images "${IMAGES[@]}"
run_gpu "$COCO_MODEL" visdrone_yolo26n_gpu_conf0.1_bs8 --images "${IMAGES[@]}" --conf 0.1 --batch-size 8
run_cpu "$COCO_MODEL" visdrone_yolo26n_cpu8 --images "${IMAGES[@]}"

# Run 2: VisDrone-fine-tuned model, original images plus mosaics.
ALL=("${IMAGES[@]}" "$MOSAIC2" "$MOSAIC4")
run_gpu "$VD_MODEL" vdft_yolo26n_gpu --images "${ALL[@]}"
run_gpu "$VD_MODEL" vdft_yolo26n_gpu_conf0.1_bs8 --images "${ALL[@]}" --conf 0.1 --batch-size 8
run_gpu "$VD_MODEL" vdft_yolo26n_gpu_img640_conf0.1_bs8 --images "${ALL[@]}" --conf 0.1 --batch-size 8 --image-size 640
# CPU is slow at imgsz 1280, so skip the 4x4 mosaic and use fewer repeats.
run_cpu "$VD_MODEL" vdft_yolo26n_cpu8 --images "${IMAGES[@]}" "$MOSAIC2" --warmup 1 --repeats 5
