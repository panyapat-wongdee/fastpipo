# Preprocessing

`fpp.Preprocessor` is configured once and called on one image or a list of images. It resizes, pads, reorders
channels, normalizes, casts and lays out the batch, and returns `meta` to map boxes back to the original image.
Resizing uses `cv2.resize`, so install `opencv-python` or `opencv-python-headless`.

```python
import cv2
import fastpipo as fpp

img = cv2.imread("street.jpg")                        # BGR uint8

pre = fpp.Preprocessor(
    resize=fpp.Letterbox(640, pad_value=114),
    normalize="unit",                                 # divide by 255
    input_order="bgr",                                # required: a guessed channel order gives silently wrong colors
    output_order="rgb",                               # required
)
x, meta = pre(img)                                    # float32 (1, 3, 640, 640)

boxes = model(x)                                      # xyxy in model-input pixels, (N, 4) or (N, 4, 2)
boxes = meta.to_original(boxes)                       # back in the original image
```

## Resize

| Mode | What it does |
| --- | --- |
| `fpp.Resize(size)` | stretch to `size` |
| `fpp.Letterbox(size, square=True, stride=32, pad_value=114, center=True, scaleup=True)` | keep the aspect ratio and pad (`square=False`: pad to a multiple of `stride` only) |
| `fpp.ResizeShorter(short, max_size=None, stride=1, pad_value=0)` | shorter side to `short`, capped by `max_size` (Detectron2); batches pad to the largest image |
| `fpp.ResizeCrop(short, crop)` | shorter side to `short`, then center crop (torchvision) |
| `fpp.NoResize(stride=1, pad_value=0)` or `resize=None` | keep the size |

## Normalize

- A preset: `"none"`, `"unit"`, `"signed"`, `"imagenet"`, `"imagenet_255"`, `"caffe"`, `"clip"`.
- `fpp.Normalize(divisor, mean, std)`, one value or one per output channel; `fpp.Normalize.per_image()`.
- `fpp.Quantize(scale, zero_point)` for `int8` / `uint8` output.

The formula `(x / divisor - mean) / std` in float32 equals torchvision's `ToTensor` + `Normalize`, Ultralytics'
`/ 255` and a torch reimplementation of Detectron2's `(x - mean) / std` bit for bit. `pad_value` is in pixels before
normalization; `pad_value="mean"` pads with a normalized 0.

## Other options

- Input: `uint8`, `uint16` or `float32` arrays (any strides) or PIL images. Gray input to a 3-channel model needs
  `gray_to_3ch=True`.
- Output: `layout="nchw"` or `"nhwc"`; `dtype="float32"`, `"float16"`, `"uint8"` or `"int8"`; `pre(images, out=buf)`
  fills a preallocated array.
- In a loop over batches of one shape, reuse the output array: `buf = np.empty(pre.output_shape(images), np.float32)`
  once, then `pre(images, out=buf)`. The memory of a new large array has to be prepared by the operating system on every
  call; with 8 images of 640 x 640 in float32, reuse took a call from 21 to 13 ms. Finish with `buf` (run the model, or copy
  it) before the next call overwrites it.
- `workers=N` processes the images of a batch on N threads (default 1). A `Preprocessor` can be used before and after a
  `fork()`, so also in the workers of a PyTorch `DataLoader`.
- `pre.to_dict()` / `Preprocessor.from_dict()` save and restore the configuration; `meta.to_dict()` the metadata.
- Not included: color-to-gray conversion, GPU tensors, augmentation.

The rules and their tests are in [semantics](../semantics.md#v07-preprocessing-rules).

## See also

- Notebook: [preprocessing](../examples/preprocessing.ipynb), a photo through `Letterbox` and `Resize`, checked
  against Ultralytics and torchvision.
- API: [preprocessing](../api/preprocess.md).
