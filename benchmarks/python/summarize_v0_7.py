"""Markdown tables for benchmarks/results/v0.7/preprocess.json (kernel and full preprocess)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CASES = {
    "letterbox640": "Letterbox(640), `unit`",
    "shorter800_max1333": "ResizeShorter(800, max_size=1333, stride=32), `imagenet`",
    "resizecrop256_224": "ResizeCrop(256, 224), `imagenet`",
}


def cell(v):
    d = 2 if v["median_ms"] < 10 else 1
    return f"{v['median_ms']:.{d}f} ({v['p95_ms']:.{d}f})"


def ratio(ref, got):
    return f"{ref['median_ms'] / got['median_ms']:.2f}×"


def main(path):
    data = json.loads(Path(path).read_text())
    rows = data["results"]
    print("| input | batch | case | kernel: NumPy chain / FastPiPo | full: NumPy chain / FastPiPo | cv2.resize alone |")
    print("| --- | ---: | --- | --- | --- | ---: |")
    for r in rows:
        v = r["variants"]
        h, w = r["shape_hw"]
        print(f"| {h}×{w} | {r['batch']} | {CASES[r['case']]} | "
              f"{cell(v['kernel_numpy_chain'])} / {cell(v['kernel_fastpipo'])} = **{ratio(v['kernel_numpy_chain'], v['kernel_fastpipo'])}** | "
              f"{cell(v['full_numpy_chain'])} / {cell(v['full_fastpipo'])} = **{ratio(v['full_numpy_chain'], v['full_fastpipo'])}** | "
              f"{cell(v['full_cv2_resize_only'])} |")
    print()
    print("| input | batch | `Resize(640, 640)` + `unit`: cv2.dnn.blobFromImages / FastPiPo | ResizeCrop(256, 224): torchvision PIL pipeline / FastPiPo |")
    print("| --- | ---: | --- | --- |")
    by = {(tuple(r["shape_hw"]), r["batch"], r["case"]): r["variants"] for r in rows}
    for (shape, b, case), v in by.items():
        if case != "letterbox640":
            continue
        crop = by.get((shape, b, "resizecrop256_224"), {})
        tv = crop.get("full_torchvision_pil_different_resize")
        tvcell = f"{cell(tv)} / {cell(crop['full_fastpipo'])} = **{ratio(tv, crop['full_fastpipo'])}**" if tv else "skipped"
        print(f"| {shape[0]}×{shape[1]} | {b} | {cell(v['plainresize640_cv2_blobFromImages'])} / {cell(v['plainresize640_fastpipo'])} = "
              f"**{ratio(v['plainresize640_cv2_blobFromImages'], v['plainresize640_fastpipo'])}** | {tvcell} |")


def extra_tables(rows):
    print("\n\n### Other input and output types (kernel level, `Letterbox(640)`, batch 1)\n")
    print("| input | uint16 in, float32 out | float32 in, float32 out | uint8 in, float16 out | uint8 in, int8 quantized out |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        v = r["variants"]
        if r["case"] != "letterbox640" or r["batch"] != 1 or "kernel_u16_in_f32_out_fastpipo" not in v:
            continue
        cells = [f"{cell(v[f'kernel_{n}_numpy_chain'])} / {cell(v[f'kernel_{n}_fastpipo'])} = **{ratio(v[f'kernel_{n}_numpy_chain'], v[f'kernel_{n}_fastpipo'])}**"
                 for n in ("u16_in_f32_out", "f32_in_f32_out", "u8_in_f16_out", "u8_in_i8_quantized_out")]
        h, w = r["shape_hw"]
        print(f"| {h}×{w} | " + " | ".join(cells) + " |")
    print("\n### Batch of 8: `workers=1` and `workers=4` (full call)\n")
    print("| input | case | workers=1 | workers=4 | speedup |")
    print("| --- | --- | ---: | ---: | ---: |")
    for r in rows:
        v = r["variants"]
        if r["batch"] != 8 or "full_fastpipo_workers4" not in v:
            continue
        h, w = r["shape_hw"]
        print(f"| {h}×{w} | {CASES[r['case']]} | {cell(v['full_fastpipo'])} | {cell(v['full_fastpipo_workers4'])} | **{ratio(v['full_fastpipo'], v['full_fastpipo_workers4'])}** |")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/v0.7/preprocess.json"
    main(path)
    extra_tables(json.loads(Path(path).read_text())["results"])
