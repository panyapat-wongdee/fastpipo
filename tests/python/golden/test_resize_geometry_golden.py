"""Geometry against Ultralytics `LetterBox` and torchvision `Resize` + `CenterCrop` (run only, never imported by the package)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fastpipo._resize import Letterbox, ResizeCrop  # noqa: E402

PAD = 114


def _shapes():
    rng = np.random.default_rng(7)
    fixed = [(1, 640), (640, 1), (1, 1), (433, 650), (479, 640), (640, 479), (480, 641), (37, 53), (1080, 1920),
             (2, 4000), (4000, 2), (650, 433)]
    rand = [(int(a), int(b)) for a, b in rng.integers(2, 1500, size=(28, 2))]
    return fixed + rand


SHAPES = _shapes()


def _fastpipo_letterbox(img, mode):
    g = mode.geometry(*img.shape[:2])
    resized = mode.resize(img, g)
    left, top, right, bottom = g.pad
    out = np.full((resized.shape[0] + top + bottom, resized.shape[1] + left + right, 3), PAD, np.uint8)
    out[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return out, g


@pytest.mark.parametrize("square", [True, False])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("scaleup", [True, False])
@pytest.mark.parametrize("size,stride", [(640, 32), (650, 32), (416, 64)])
def test_letterbox_matches_ultralytics(square, center, scaleup, size, stride):
    LetterBox = pytest.importorskip("ultralytics.data.augment").LetterBox
    rng = np.random.default_rng(0)
    for h, w in SHAPES:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        ref = LetterBox((size, size), auto=not square, scaleup=scaleup, center=center, stride=stride,
                        padding_value=PAD)(image=img)
        mode = Letterbox(size, square=square, stride=stride, pad_value=PAD, center=center, scaleup=scaleup)
        got, g = _fastpipo_letterbox(img, mode)
        assert got.shape == ref.shape, (h, w)
        assert np.array_equal(got, ref), (h, w)
        if square:
            assert g.fixed_output == (size, size)


def _torchvision_crop(h, w, short, crop):
    import torch
    from torchvision.transforms import CenterCrop, Resize

    x = torch.zeros(1, h, w)
    resized = Resize(short, antialias=True)(x)
    rh, rw = resized.shape[-2:]
    # locate the crop window with a tagged image: value = row * 100000 + col
    ys, xs = torch.meshgrid(torch.arange(rh), torch.arange(rw), indexing="ij")
    tagged = (ys * 100000 + xs).float()[None]
    out = CenterCrop(crop)(tagged)
    return (rh, rw), out.shape[-2:], int(out[0, 0, 0].item()) // 100000, int(out[0, 0, 0].item()) % 100000


@pytest.mark.parametrize("short,crop", [(256, 224), (256, (200, 224)), (100, 64), (7, 3)])
def test_resize_crop_matches_torchvision(short, crop):
    pytest.importorskip("torchvision")
    for h, w in SHAPES:
        if max(h, w) > 8 * min(h, w):
            continue  # keeps the torchvision tensors small
        mode = ResizeCrop(short, crop)
        ch, cw = (crop, crop) if isinstance(crop, int) else crop
        try:
            g = mode.geometry(h, w)
        except ValueError:
            continue  # torchvision would pad; FastPiPo rejects
        (rh, rw), (oh, ow), top, left = _torchvision_crop(h, w, short, crop)
        assert g.resized_shape == (rh, rw), (h, w)
        assert (oh, ow) == (ch, cw)
        assert g.crop == (left, top), (h, w)
