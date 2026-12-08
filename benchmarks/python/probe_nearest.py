"""Probe the nearest-neighbour source-index rules of torch and OpenCV (needs torch and cv2).

Compares the index ramps that `torch.nn.functional.interpolate(mode="nearest")` and
`cv2.resize(..., interpolation=cv2.INTER_NEAREST)` produce with the closed-form rules that
FastPiPo implements, over source sizes 1-300 and target sizes 1-1200. Run in an environment with
torch and opencv-python; prints the number of mismatches of each rule (0 means the rule is exact).
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def torch_ramp(n_in: int, n_out: int) -> np.ndarray:
    ramp = torch.arange(n_in, dtype=torch.float32).reshape(1, 1, 1, n_in)
    return F.interpolate(ramp, size=(1, n_out), mode="nearest").numpy().reshape(-1).astype(np.int64)


def cv2_ramp(n_in: int, n_out: int) -> np.ndarray:
    ramp = np.arange(n_in, dtype=np.int32).reshape(1, n_in)
    return cv2.resize(ramp, (n_out, 1), interpolation=cv2.INTER_NEAREST).reshape(-1).astype(np.int64)


def rule_torch(n_in: int, n_out: int) -> np.ndarray:
    j = np.arange(n_out)
    if n_in == n_out:
        return j
    scale = np.float32(n_in) / np.float32(n_out)
    return np.minimum(np.floor(j.astype(np.float32) * scale).astype(np.int64), n_in - 1)


def rule_torch_plain(n_in: int, n_out: int) -> np.ndarray:
    j = np.arange(n_out)
    scale = np.float32(n_in) / np.float32(n_out)
    return np.minimum(np.floor(j.astype(np.float32) * scale).astype(np.int64), n_in - 1)


def rule_cv2(n_in: int, n_out: int) -> np.ndarray:
    j = np.arange(n_out)
    inv = 1.0 / (n_out / n_in)
    return np.minimum(np.floor(j * inv).astype(np.int64), n_in - 1)


def main() -> None:
    bad = {"torch": 0, "torch_plain": 0, "cv2": 0}
    differ = 0  # pairs where the torch rule and the cv2 rule choose a different source index somewhere
    total = 0
    for n_in in range(1, 301):
        for n_out in range(1, 1201):
            total += 1
            t = torch_ramp(n_in, n_out)
            c = cv2_ramp(n_in, n_out)
            bad["torch"] += not np.array_equal(t, rule_torch(n_in, n_out))
            bad["torch_plain"] += not np.array_equal(t, rule_torch_plain(n_in, n_out))
            bad["cv2"] += not np.array_equal(c, rule_cv2(n_in, n_out))
            differ += not np.array_equal(t, c)
    print(f"size pairs: {total}")
    for name, count in bad.items():
        print(f"{name}: {count} mismatching pairs")
    print(f"torch and cv2 pick a different source index in {differ} of {total} pairs ({100 * differ / total:.2f}%)")


if __name__ == "__main__":
    main()
