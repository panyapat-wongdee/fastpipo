# Preprocessing

`fpp.Preprocessor` is configured once and called on one image or a list of images. It resizes, pads, reorders channels,
normalizes, casts and lays out the batch, and returns `meta` to map boxes back to the original image. Resizing uses
`cv2.resize`: install `opencv-python` or `opencv-python-headless` (one of them, imported only when a mode resizes).
The channel orders have no default, because guessing them gives silently wrong colors.

```python
import cv2
import fastpipo as fpp

img = cv2.imread("street.jpg")                        # BGR uint8

pre = fpp.Preprocessor(
    resize=fpp.Letterbox(640, pad_value=114),
    normalize="unit",                                 # divide by 255
    input_order="bgr",                                # required, no default
    output_order="rgb",                               # required, no default
)
x, meta = pre(img)                                    # float32 (1, 3, 640, 640)

boxes = model(x)                                      # xyxy in model-input pixels, shape (N, 4) or (N, 4, 2)
boxes = meta.to_original(boxes)                       # back in the original image
```

| Resize mode | What it does |
| --- | --- |
| `fpp.Resize(size)` | stretch to `size` |
| `fpp.Letterbox(size, square=True, stride=32, pad_value=114, center=True, scaleup=True)` | keep the aspect ratio, pad (`square=False`: pad to a multiple of `stride` only) |
| `fpp.ResizeShorter(short, max_size=None, stride=1, pad_value=0)` | shorter side to `short`, capped by `max_size` (Detectron2 rule); batches pad to the largest image |
| `fpp.ResizeCrop(short, crop)` | shorter side to `short`, then center crop (torchvision rule) |
| `fpp.NoResize(stride=1, pad_value=0)` or `resize=None` | keep the size |

`normalize` is a preset name (`"none"`, `"unit"`, `"signed"`, `"imagenet"`, `"imagenet_255"`, `"caffe"`, `"clip"`),
`fpp.Normalize(divisor, mean, std)` with a number or one value per output channel (in `output_order`),
or `fpp.Normalize.per_image()`; `fpp.Quantize(scale, zero_point)` gives `int8` / `uint8` output. The formula is
`(x / divisor - mean) / std` in float32, so the result equals torchvision's `ToTensor` + `Normalize`, Ultralytics' `/ 255`
and a torch reimplementation of Detectron2's `(x - mean) / std` bit for bit (Detectron2 itself is not installed in the tests). `pad_value` is in pixel units before normalization (a number or one per
channel); `pad_value="mean"` pads with a normalized 0. Inputs are `uint8`, `uint16` or `float32` NumPy arrays (any strides)
or PIL images; `layout` is `"nchw"` or `"nhwc"`; `dtype` is `"float32"`, `"float16"`, `"uint8"` or `"int8"`;
`pre(images, out=buffer)` fills a preallocated array; `workers=N` runs the images of a batch on N threads (default 1; it pays off for large per-image work). Gray input to a 3-channel model needs `gray_to_3ch=True`.
`pre.to_dict()` / `Preprocessor.from_dict()` save and restore the configuration, and `meta.to_dict()` the per-image metadata.

Not included: converting color to gray, GPU tensors,
augmentation. The rules and their tests are in [semantics](../semantics.md#v07-preprocessing-rules).

## Notebook

[preprocessing](../examples/preprocessing.ipynb): a photo through `Letterbox` and `Resize`, checked against Ultralytics and torchvision.

## API reference

- [Preprocessing](../api/preprocess.md)
