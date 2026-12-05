"""Float output against torchvision, Ultralytics and the Detectron2 formula, bit for bit (run only)."""

import numpy as np
import pytest

import fastpipo as fpp

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
tv = pytest.importorskip("torchvision")


def _image(h, w, seed):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("preset,mean,std", [
    ("imagenet", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ("clip", (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ("signed", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
@pytest.mark.parametrize("shape", [(37, 53), (224, 224), (480, 640), (1, 9)])
def test_matches_torchvision_to_tensor_and_normalize(preset, mean, std, shape):
    from torchvision import transforms as T

    img = _image(*shape, seed=1)  # an RGB array
    resized = cv2.resize(img, (64, 48), interpolation=cv2.INTER_LINEAR)
    ref = T.Normalize(mean, std)(T.ToTensor()(resized)).numpy()
    pre = fpp.Preprocessor(resize=fpp.Resize((48, 64)), normalize=preset, input_order="rgb", output_order="rgb")
    x, _ = pre(img)
    assert np.array_equal(x[0], ref)


@pytest.mark.parametrize("shape", [(37, 53), (480, 640), (433, 650), (1080, 1920)])
def test_unit_matches_ultralytics_letterbox_divided_by_255(shape):
    LetterBox = pytest.importorskip("ultralytics.data.augment").LetterBox
    bgr = _image(*shape, seed=2)
    lb = LetterBox((640, 640), auto=False, stride=32)(image=bgr)
    ref = np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1)).astype(np.float32) / np.float32(255)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(640, pad_value=114), normalize="unit", input_order="bgr",
                           output_order="rgb")
    x, _ = pre(bgr)
    assert np.array_equal(x[0], ref)


@pytest.mark.parametrize("name,mean,std", [
    ("caffe", (103.53, 116.28, 123.675), (1.0, 1.0, 1.0)),
    ("imagenet_255", (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)),
])
def test_matches_torch_float32_mean_std_as_detectron2_computes_it(name, mean, std):
    bgr = _image(60, 80, seed=3)
    order = "bgr" if name == "caffe" else "rgb"
    img = bgr if order == "bgr" else np.ascontiguousarray(bgr[..., ::-1])
    t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    ref = ((t - m) / s).numpy()
    pre = fpp.Preprocessor(resize=None, normalize=name, input_order=order, output_order=order)
    x, _ = pre(img)
    assert np.array_equal(x[0], ref)
