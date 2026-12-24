"""`Preprocessor`: resize, pad, channel order, normalize, dtype and layout in one configured, reusable object."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import numpy as np

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_bool, check_int, check_option
from ._meta import BatchMeta, ImageMeta
from ._normalize import Normalize, Quantize, resolve_normalize
from ._resize import Letterbox, NoResize, Resize, ResizeCrop, ResizeShorter, _Mode, resize_from_dict

_log = logging.getLogger("fastpipo")

_IN_CHANNELS = {"rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4, "gray": 1}
_OUT_CHANNELS = {"rgb": 3, "bgr": 3, "gray": 1}
_SRC_CHANNELS = {
    ("rgb", "rgb"): (0, 1, 2), ("rgb", "bgr"): (2, 1, 0), ("bgr", "rgb"): (2, 1, 0), ("bgr", "bgr"): (0, 1, 2),
    ("rgba", "rgb"): (0, 1, 2), ("rgba", "bgr"): (2, 1, 0), ("bgra", "rgb"): (2, 1, 0), ("bgra", "bgr"): (0, 1, 2),
    ("gray", "gray"): (0,), ("gray", "rgb"): (0, 0, 0), ("gray", "bgr"): (0, 0, 0),
}
_PIL_MODES = {"RGB": "rgb", "RGBA": "rgba", "L": "gray"}
_OUT_DTYPES: dict[str, Any] = {"float32": np.float32, "float16": np.float16, "uint8": np.uint8, "int8": np.int8}
_OUT_KIND = {"float32": "f32", "float16": "f16", "uint8": "u8", "int8": "i8"}
_IN_KIND = {np.dtype(np.uint8): "u8", np.dtype(np.uint16): "u16", np.dtype(np.float32): "f32"}


def _ceil(v: int, stride: int) -> int:
    return -(-v // stride) * stride


def _is_raw_u8_range(a: np.ndarray) -> bool:
    """True when every value is an integer in 0..255, so a cast to uint8 changes nothing."""
    if a.dtype == np.uint8:
        return True
    if a.dtype == np.uint16:
        return int(a.max()) <= 255
    return bool(a.min() >= 0 and a.max() <= 255 and np.array_equal(a, np.floor(a)))


def _may_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    try:
        return bool(np.shares_memory(a, b, max_work=100_000))
    except np.exceptions.TooHardError:
        return True  # too hard to decide: refuse rather than risk a corrupted result


def _is_pil(x: Any) -> bool:
    return type(x).__module__.startswith("PIL") and hasattr(x, "mode") and hasattr(x, "size")


class Preprocessor:
    """Turns one image or a list of images into a model-ready batch and a :class:`BatchMeta`.

    All arguments are keyword-only. ``resize``, ``normalize``, ``input_order`` and ``output_order`` have no
    default: the channel order of the input and of the model are never guessed.
    """

    def __init__(self, *, resize: Letterbox | Resize | ResizeShorter | ResizeCrop | NoResize | None, normalize: str | Normalize, input_order: str, output_order: str, gray_to_3ch: bool = False,
                 layout: str = "nchw", dtype: str = "float32", quantize: Quantize | None = None,
                 workers: int = 1) -> None:
        gray_to_3ch = check_bool(gray_to_3ch, "gray_to_3ch")
        input_order = check_option(input_order, "input_order", tuple(_IN_CHANNELS))
        output_order = check_option(output_order, "output_order", tuple(_OUT_CHANNELS))
        layout = check_option(layout, "layout", ("nchw", "nhwc"))
        dtype = check_option(dtype, "dtype", tuple(_OUT_DTYPES))
        if resize is None:
            resize = NoResize()
        if not isinstance(resize, _Mode):
            raise TypeError("resize must be one of fpp.Resize, Letterbox, ResizeShorter, ResizeCrop, NoResize or None")
        self.workers = check_int(workers, "workers", minimum=1)
        self._pool: tuple[int, ThreadPoolExecutor] | None = None  # with the id of the process that made it
        if quantize is not None and not isinstance(quantize, Quantize):
            raise TypeError(f"quantize must be an fpp.Quantize or None, got {type(quantize).__name__}")

        gray_in, gray_out = input_order == "gray", output_order == "gray"
        if gray_in and not gray_out and not gray_to_3ch:
            raise ValueError(
                f"input_order='gray' with output_order={output_order!r} needs gray_to_3ch=True "
                "(the gray channel is copied to three channels; nothing is converted silently)"
            )
        if gray_to_3ch and (not gray_in or gray_out):
            raise ValueError("gray_to_3ch only applies to input_order='gray' with output_order 'rgb' or 'bgr'")
        if gray_out and not gray_in:
            raise ValueError("converting a color image to gray is not supported; convert it before preprocessing")

        self.resize = resize
        self.input_order, self.output_order = input_order, output_order
        self.gray_to_3ch = gray_to_3ch
        self.layout, self.dtype, self.quantize = layout, dtype, quantize
        self.normalize = resolve_normalize(normalize, output_order)
        self._channels = _OUT_CHANNELS[output_order]
        self._src = _SRC_CHANNELS[(input_order, output_order)]

        self._f64 = self.normalize.arithmetic == "float64"
        if self._f64 and (dtype != "float32" or quantize is not None):
            raise ValueError(
                "Normalize(arithmetic='float64') needs dtype='float32' and no quantize "
                "(the result is the float64 value rounded once to float32)"
            )
        if self.normalize.is_per_image:
            self._consts = None
            raw = False
        else:
            self._consts = self.normalize.constants(self._channels)
            d, m, s = self._consts
            raw = bool((d == 1).all() and (m == 0).all() and (s == 1).all())
            if self._f64:
                self._consts = self.normalize.constants64(self._channels)
        self._raw = raw
        if dtype == "int8" and quantize is None:
            raise ValueError("dtype='int8' needs quantize=fpp.Quantize(scale, zero_point)")
        if dtype == "uint8" and quantize is None and not raw:
            raise ValueError(
                "dtype='uint8' without quantize returns raw pixels and needs normalize='none'; "
                "pass quantize=fpp.Quantize(scale, zero_point) to quantize a normalized value"
            )
        if quantize is not None and dtype not in ("uint8", "int8"):
            raise ValueError("quantize is only valid with dtype='uint8' or 'int8'")
        self._raw_u8 = dtype == "uint8" and quantize is None
        if quantize is not None:
            info = np.iinfo(_OUT_DTYPES[dtype])
            if not info.min <= quantize.zero_point <= info.max:
                raise ValueError(
                    f"zero_point {quantize.zero_point} is outside the {dtype} range {info.min}..{info.max}"
                )

        self._pad_mean, self._pad_px = self._resolve_pad(resize.pad_value)
        if self._consts is not None:
            self._pad_out_const: list[float] | None = self._pad_out(self._pad_px, *self._consts)
        else:
            self._pad_out_const = None

    # ---- construction helpers -----------------------------------------------------------

    def _resolve_pad(self, pad_value):
        if isinstance(pad_value, str):  # "mean"
            if self._raw_u8:
                raise ValueError("pad_value='mean' is not allowed with raw uint8 output; write the pixel value (e.g. 0)")
            return True, None
        values = pad_value if isinstance(pad_value, tuple) else (pad_value,)
        if len(values) not in (1, self._channels):
            raise ValueError(
                f"pad_value has {len(values)} values but the output has {self._channels} channels"
            )
        if self._raw_u8:
            for v in values:
                if float(v) != int(v) or not 0 <= v <= 255:
                    raise ValueError(f"pad_value must be an integer in 0..255 for raw uint8 output, got {v!r}")
        px = np.broadcast_to(np.asarray(values, dtype=np.float32), (self._channels,)).copy()
        return False, px

    def _pad_out(self, pad_px, div, mean, std) -> list[float]:
        """The pad value in output units: the kernel's float32 formula, then quantize."""
        if pad_px is None:
            y = np.zeros(self._channels, dtype=np.float32)
        else:
            y = ((pad_px / div) - mean) / std
        if self.quantize is not None:
            info = np.iinfo(_OUT_DTYPES[self.dtype])
            y = np.clip(np.rint(y / np.float32(self.quantize.scale)) + np.float32(self.quantize.zero_point),
                        info.min, info.max)
        return [float(v) for v in y]

    # ---- inputs -------------------------------------------------------------------------

    def _to_array(self, im: Any, label: str) -> np.ndarray:
        if _is_pil(im):
            expected = _PIL_MODES.get(im.mode)
            if expected is None:
                raise ValueError(f"{label}: PIL mode {im.mode!r} is not supported; convert to 'RGB', 'RGBA' or 'L'")
            if expected != self.input_order:
                raise ValueError(
                    f"{label}: PIL mode {im.mode!r} contradicts input_order={self.input_order!r}"
                )
            return np.asarray(im)
        if isinstance(im, np.ndarray):
            return im
        raise TypeError(
            f"{label} must be a NumPy array or a PIL image, got {type(im).__name__}; "
            "convert tensors with .numpy() first"
        )

    def _check(self, a: np.ndarray, label: str) -> np.ndarray:
        if a.ndim == 4:
            raise ValueError(f"{label}: got a 4-D array; pass a list of images for a batch")
        if a.dtype not in _IN_KIND:
            native = a.dtype.newbyteorder("=")
            if a.dtype.kind in "uf" and native in _IN_KIND:
                a = a.astype(native)
            else:
                raise ValueError(f"{label}: unsupported dtype {a.dtype}; use uint8, uint16 or float32")
        want = _IN_CHANNELS[self.input_order]
        if self.input_order == "gray" and a.ndim == 2:
            a = a[..., None]
        if a.ndim != 3 or a.shape[2] != want:
            raise ValueError(
                f"{label}: input_order={self.input_order!r} needs {want} channel(s), got array of shape {a.shape}"
            )
        if a.shape[0] < 1 or a.shape[1] < 1:
            raise ValueError(f"{label}: image must have at least one pixel per side, got shape {a.shape}")
        if a.dtype == np.float32 and not np.isfinite(a).all():
            raise ValueError(f"{label}: image contains NaN or inf")
        if self._raw_u8 and not _is_raw_u8_range(a):
            raise ValueError(f"{label}: raw uint8 output needs integer pixel values in 0..255")
        return a

    def _inspect(self, images):
        if isinstance(images, (list, tuple)):
            items = [self._to_array(im, f"images[{i}]") for i, im in enumerate(images)]
            labels = [f"images[{i}]" for i in range(len(items))]
        else:
            items, labels = [self._to_array(images, "image")], ["image"]
        arrays = [self._check(a, lab) for a, lab in zip(items, labels)]
        for a, lab in zip(arrays[1:], labels[1:]):
            if a.dtype != arrays[0].dtype:
                raise ValueError(f"{lab}: dtype {a.dtype} differs from images[0] ({arrays[0].dtype})")
        return arrays, labels

    def _batch_size(self, geoms) -> tuple[int, int]:
        fixed = self.resize.fixed_output_shape()
        if fixed is not None:
            return fixed
        if not geoms:
            raise ValueError(
                "an empty list needs a resize mode with a fixed output size "
                "(Resize, Letterbox(square=True) or ResizeCrop)"
            )
        eh = max(g.valid_shape[0] + g.pad[1] + g.pad[3] for g in geoms)
        ew = max(g.valid_shape[1] + g.pad[0] + g.pad[2] for g in geoms)
        s = self.resize.stride
        return _ceil(eh, s), _ceil(ew, s)

    def _shape(self, n: int, hw: tuple[int, int]) -> tuple[int, ...]:
        c, (h, w) = self._channels, hw
        return (n, c, h, w) if self.layout == "nchw" else (n, h, w, c)

    def output_shape(self, images: Any) -> tuple[int, ...]:
        """The shape of the batch for these images, for allocating ``out=``."""
        arrays, _ = self._inspect(images)
        geoms = [self.resize.geometry(a.shape[0], a.shape[1]) for a in arrays]
        return self._shape(len(arrays), self._batch_size(geoms))

    # ---- call ---------------------------------------------------------------------------

    def __call__(self, images: Any, *, out: np.ndarray | None = None) -> tuple[np.ndarray, BatchMeta]:
        """Preprocess one image (an array) or a list of images of one dtype into ``(batch, meta)``.

        ``batch`` has the shape ``output_shape(images)`` and the configured ``dtype`` and ``layout``; images
        smaller than the batch are padded right and bottom (``ImageMeta.batch_pad``). ``meta`` maps boxes and
        points between the batch and each original image. ``out=`` writes into a preallocated C-contiguous array
        of that shape and dtype, which must not share memory with an input; reusing one array for every batch is
        faster than allocating a new one. Nothing is written before every image has been checked and resized.
        """
        arrays, labels = self._inspect(images)
        if self._f64 and arrays and arrays[0].dtype != np.uint8:
            raise ValueError(
                f"Normalize(arithmetic='float64') needs uint8 input, got {arrays[0].dtype} "
                "(the crops of rtmlib and transformers are uint8)"
            )
        geoms = [self.resize.geometry(a.shape[0], a.shape[1]) for a in arrays]
        H, W = self._batch_size(geoms)
        shape = self._shape(len(arrays), (H, W))
        np_dtype = _OUT_DTYPES[self.dtype]
        if out is None:
            batch = np.empty(shape, dtype=np_dtype)
        else:
            if not isinstance(out, np.ndarray):
                raise TypeError(f"out must be a NumPy array, got {type(out).__name__}")
            if out.shape != shape or out.dtype != np_dtype:
                raise ValueError(f"out must have shape {shape} and dtype {self.dtype}, got {out.shape} {out.dtype}")
            if not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError("out must be a C-contiguous, writable array")
            for a, lab in zip(arrays, labels):
                if _may_overlap(a, out):
                    raise ValueError(f"out must not share memory with {lab}: the output is written before the input is read")
            batch = out

        # Phase 1: everything that can fail (cv2, statistics) runs before the first write to the output.
        def prepare(i):
            a, g, lab = arrays[i], geoms[i], labels[i]
            resized = self.resize.resize(a, g)
            cx, cy = g.crop
            vh, vw = g.valid_shape
            valid = resized[cy : cy + vh, cx : cx + vw]
            if self._raw_u8 and resized is not a and not _is_raw_u8_range(valid):
                raise ValueError(
                    f"{lab}: after resizing, raw uint8 output needs integer values in 0..255 "
                    "(the interpolation produced others); use uint8 input or quantize"
                )
            if self._consts is not None:
                div, mean, std = self._consts
                pad_out = self._pad_out_const
            else:
                mean, std = self.normalize.image_constants(valid[..., list(self._src)])
                div = np.ones(self._channels, dtype=np.float32)
                pad_out = self._pad_out(self._pad_px, div, mean, std)
            return valid, div, mean, std, pad_out

        n = len(arrays)
        prepared = self._map(prepare, n)

        kernel = getattr(_core, f"pack_{_IN_KIND[arrays[0].dtype]}_{_OUT_KIND[self.dtype]}") if arrays else None
        q = self.quantize

        def pack_one(i):
            a, g = arrays[i], geoms[i]
            valid, div, mean, std, pad_out = prepared[i]
            left, top, right, bottom = g.pad
            ew, eh = valid.shape[1] + left + right, valid.shape[0] + top + bottom
            bw, bh = W - ew, H - eh
            dst = batch[i]
            if self.dtype == "float16":
                dst = dst.view(np.uint16)
            kernel(valid, dst, top, left, list(self._src), div.tolist(), mean.tolist(), std.tolist(), pad_out,
                   q is not None, q.scale if q else 1.0, q.zero_point if q else 0, self.layout == "nchw", self._f64)
            h, w = a.shape[:2]
            rh, rw = g.resized_shape
            return ImageMeta((h, w), (rh, rw), (rw / w, rh / h), g.crop, (left, top, right + bw, bottom + bh),
                             (bw, bh), (H, W))

        metas = self._map(pack_one, n)
        return batch, BatchMeta(metas)

    def _map(self, fn, n: int) -> list:
        """fn(0..n-1) in order; on a thread pool when workers > 1 (cv2 and the kernel release the GIL)."""
        if self.workers == 1 or n < 2:
            return [fn(i) for i in range(n)]
        pool = self._pool
        if pool is None or pool[0] != os.getpid():  # after a fork the threads of the parent's pool do not exist
            pool = os.getpid(), ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="fastpipo")
            self._pool = pool
        return list(pool[1].map(fn, range(n)))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pool"] = None  # a thread pool cannot be pickled or copied; the clone makes its own
        return state

    # ---- plumbing -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "resize": self.resize.to_dict(),
            "normalize": self.normalize.to_dict(),
            "input_order": self.input_order,
            "output_order": self.output_order,
            "gray_to_3ch": self.gray_to_3ch,
            "layout": self.layout,
            "dtype": self.dtype,
            "quantize": None if self.quantize is None else self.quantize.to_dict(),
            "workers": self.workers,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        return cls(
            resize=cast(Any, resize_from_dict(d["resize"])),
            normalize=Normalize.from_dict(d["normalize"]),
            input_order=d["input_order"],
            output_order=d["output_order"],
            gray_to_3ch=d["gray_to_3ch"],
            layout=d["layout"],
            dtype=d["dtype"],
            quantize=None if d["quantize"] is None else Quantize.from_dict(d["quantize"]),
            workers=d.get("workers", 1),
        )

    def __repr__(self) -> str:
        return (f"Preprocessor(resize={self.resize!r}, normalize={self.normalize!r}, input_order={self.input_order!r}, "
                f"output_order={self.output_order!r}, gray_to_3ch={self.gray_to_3ch}, layout={self.layout!r}, "
                f"dtype={self.dtype!r}, quantize={self.quantize!r}, workers={self.workers})")
