"""Every external input of the benchmarks: datasets, models, checkpoints, code, and the inputs built from them.

An entry says where the input comes from, under which license, how to cite it, and how to check the download.
Licenses and checksums are copied from the source, never guessed. `DATA.md` is generated from this module
(`python benchmarks/run.py data`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["dataset", "model", "checkpoint", "code", "derived"]


@dataclass(frozen=True)
class Recipe:
    """How a derived input is built: from which catalogue ids, by which function, keyed by which libraries."""

    sources: tuple[str, ...]
    builder: str  # "module:function"; called with {"inputs": {id: Path}, "out_dir": Path, "spec": dict, "device": str}
    key_libs: tuple[str, ...] = ()
    device: bool = False
    spec: dict | None = None


@dataclass(frozen=True)
class Source:
    id: str
    name: str
    version: str
    kind: Kind
    url: str
    license: str
    license_url: str
    citation: str
    sha256: str  # of the downloaded file; for kind "code" the git commit that `version` names; "" for derived
    size_bytes: int
    fetch: Literal["auto", "manual"]
    terms: str = ""  # restrictions the reader must know before downloading (academic use only, AGPL, ...)
    steps: str = ""  # what to do by hand when fetch == "manual"
    unpack: Literal["zip", "tar.gz", None] = None
    recipe: Recipe | None = None
    filename: str = ""  # the downloaded file's name when the URL does not end with it


CATALOGUE: dict[str, Source] = {}


def add(source: Source) -> Source:
    if source.id in CATALOGUE:
        raise ValueError(f"catalogue id {source.id!r} is defined twice")
    CATALOGUE[source.id] = source
    return source


# ---------------------------------------------------------------------------------------------------------------------
# The inputs. Sizes and sha256 are those of the files the URLs serve (GitHub release digests, Hugging Face LFS ids, or
# a download hashed once; Zenodo's md5 was matched first for the 6.8 GB LUNA16 file). Ports add the inputs they need.

_ULTRALYTICS_LICENSE = "AGPL-3.0"
_ULTRALYTICS_LICENSE_URL = "https://github.com/ultralytics/ultralytics/blob/main/LICENSE"
_ASSETS = "https://github.com/ultralytics/assets/releases/download"
_DOTA_TERMS = (
    "DOTA images and annotations are for academic use only; the images come from sources with their own terms "
    "(Google Earth, GF-2, JL-1). Used here by a non-commercial project, never redistributed."
)
_DOTA_CITATION = (
    "Xia et al., DOTA: A Large-Scale Dataset for Object Detection in Aerial Images, CVPR 2018 "
    "(https://captain-whu.github.io/DOTA/dataset.html)"
)

add(Source(
    id="visdrone-det-val", name="VisDrone2019-DET val (548 images)", version="2019", kind="dataset",
    url=f"{_ASSETS}/v0.0.0/VisDrone2019-DET-val.zip",
    license="No license stated by the VisDrone repository", license_url="https://github.com/VisDrone/VisDrone-Dataset",
    citation=("Zhu, Wen, Du, Bian, Fan, Hu, Ling, Detection and tracking meet drones challenge, IEEE TPAMI 44(11), "
              "7380-7399, 2021"),
    sha256="abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9", size_bytes=81638851, fetch="auto",
    terms="The VisDrone repository states no license; cite the paper. Used here only to run benchmarks, never "
          "redistributed. This is Ultralytics' copy of the validation split.",
    unpack="zip",
))
add(Source(
    id="dota8", name="DOTA8 (8 images of DOTA-v1.0)", version="Ultralytics assets v0.0.0", kind="dataset",
    url=f"{_ASSETS}/v0.0.0/dota8.zip", license="DOTA: academic use only",
    license_url="https://captain-whu.github.io/DOTA/dataset.html", citation=_DOTA_CITATION,
    sha256="6f901955660fc5c613a0389f44240db359f07741effb48afc99d17155ee3e7ec", size_bytes=1295657, fetch="auto",
    terms=_DOTA_TERMS, unpack="zip",
))
add(Source(
    id="dota-v1", name="DOTA-v1.0 (Ultralytics' DOTAv1 split, 1,024 px tiles)", version="Ultralytics assets v0.0.0",
    kind="dataset", url=f"{_ASSETS}/v0.0.0/DOTAv1.zip", license="DOTA: academic use only",
    license_url="https://captain-whu.github.io/DOTA/dataset.html", citation=_DOTA_CITATION,
    sha256="59e84c52a8e7ee0ba89ee0679dc2a95833d6a11d0debba20ca01cbb11d58b816", size_bytes=1988510024, fetch="auto",
    terms=_DOTA_TERMS, unpack="zip",
))
add(Source(
    id="luna16-subset0", name="LUNA16 subset0 (CT scans, mhd/raw)", version="Zenodo 3723295", kind="dataset",
    url="https://zenodo.org/api/records/3723295/files/subset0.zip/content", filename="subset0.zip",
    license="CC-BY-4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
    citation=("Setio et al., Validation, comparison, and combination of algorithms for automatic detection of pulmonary "
              "nodules in computed tomography images: the LUNA16 challenge, Medical Image Analysis 42, 2017. Derived "
              "from LIDC-IDRI (CC BY 3.0, The Cancer Imaging Archive): Armato et al., Medical Physics 38(2), 2011; "
              "Clark et al., Journal of Digital Imaging 26(6), 2013"),
    sha256="1a4017bd97b3af05b962f32c7eed0c8dff5471471ba4234c9a486d57fffaf139", size_bytes=6811924508, fetch="auto",
    terms="Zenodo publishes md5 1065b0f42b8c25cf29260fd924a3c3a2 for this file; 6.8 GB.", unpack="zip",
))
add(Source(
    id="luna16-datasplit", name="LUNA16 data split of the MONAI detection tutorial", version="MONAI-extra-test-data 0.8.1",
    kind="dataset",
    url="https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/"
        "LUNA16_datasplit-20220615T233840Z-001.zip",
    license="Apache-2.0", license_url="https://github.com/Project-MONAI/MONAI-extra-test-data/blob/main/LICENSE",
    citation="MONAI detection tutorial (https://github.com/Project-MONAI/tutorials/tree/main/detection)",
    sha256="0b7cfeae77cffdf02dad4fe194f5a23895390e6b0ae29c66df04f17730329a68", size_bytes=1693915, fetch="auto",
    unpack="zip",
))
add(Source(
    id="visdrone-yolo26n", name="visdrone-yolo26n (YOLO26n fine-tuned on VisDrone-DET)",
    version="Hugging Face dronefreak/visdrone-yolo26n @ c6b85f2", kind="model",
    url="https://huggingface.co/dronefreak/visdrone-yolo26n/resolve/c6b85f252207a28a03f568b4c744ffcb52866bf8/best.pt",
    filename="best.pt", license="AGPL-3.0", license_url="https://huggingface.co/dronefreak/visdrone-yolo26n",
    citation="dronefreak, DetectionBench (https://github.com/dronefreak/DetectionBench); base model Ultralytics YOLO26",
    sha256="22bce564cd5ea10b21ba81b33c71230ad1c99a7a89718e1d5f902004b6264f1f", size_bytes=5464645, fetch="auto",
    terms="AGPL-3.0 weights: downloaded and run for timing only, never committed or redistributed.",
))
add(Source(
    id="yolo26n", name="yolo26n.pt (COCO)", version="Ultralytics assets v8.4.0", kind="model",
    url=f"{_ASSETS}/v8.4.0/yolo26n.pt", license=_ULTRALYTICS_LICENSE, license_url=_ULTRALYTICS_LICENSE_URL,
    citation="Ultralytics YOLO26 (https://github.com/ultralytics/ultralytics)",
    sha256="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef", size_bytes=5544453, fetch="auto",
    terms="AGPL-3.0 weights: downloaded and run for timing only, never committed or redistributed.",
))
add(Source(
    id="yolo26n-obb", name="yolo26n-obb.pt (DOTA)", version="Ultralytics assets v8.4.0", kind="model",
    url=f"{_ASSETS}/v8.4.0/yolo26n-obb.pt", license=_ULTRALYTICS_LICENSE, license_url=_ULTRALYTICS_LICENSE_URL,
    citation="Ultralytics YOLO26 (https://github.com/ultralytics/ultralytics)",
    sha256="6f51c78197aacda4a33be77294065a9001675fb893f56227a179731b53dbd2b0", size_bytes=5907357, fetch="auto",
    terms="AGPL-3.0 weights: downloaded and run for timing only, never committed or redistributed.",
))
add(Source(
    id="yolov8m-seg", name="yolov8m-seg.pt (COCO)", version="Ultralytics assets v8.4.0", kind="model",
    url=f"{_ASSETS}/v8.4.0/yolov8m-seg.pt", license=_ULTRALYTICS_LICENSE, license_url=_ULTRALYTICS_LICENSE_URL,
    citation="Ultralytics YOLOv8 (https://github.com/ultralytics/ultralytics)",
    sha256="51fa7e5ef385efa6d5b1d8e31b73399be6ed5d7ca71bda4bd4b2794bb445c4f4", size_bytes=54921020, fetch="auto",
    terms="AGPL-3.0 weights: downloaded and run for timing only, never committed or redistributed.",
))
add(Source(
    id="actionformer", name="ActionFormer (code, imported by the 1D benchmark)",
    version="61ea7eb9308a568b0cf45e3804830836e30061de", kind="code",
    url="https://github.com/happyharrycn/actionformer_release.git", license="MIT",
    license_url="https://github.com/happyharrycn/actionformer_release/blob/main/LICENSE",
    citation="Zhang, Wu, Li, ActionFormer: Localizing Moments of Actions with Transformers, ECCV 2022",
    sha256="61ea7eb9308a568b0cf45e3804830836e30061de", size_bytes=0, fetch="auto",
    terms="Cloned into the cache and imported from there; none of its code is copied into FastPiPo. Its C++ NMS "
          "extension must be built with the installed PyTorch (`python setup.py build_ext --inplace` in libs/utils).",
))
add(Source(
    id="thumos14-i3d-features", name="THUMOS14 I3D features and annotations (thumos.tar.gz)",
    version="ActionFormer release", kind="dataset",
    url="https://drive.google.com/file/d/1zt2eoldshf99vJMDuu8jqxda55dCyhZP/view", filename="thumos.tar.gz",
    license="No license stated on the THUMOS14 page", license_url="https://www.crcv.ucf.edu/THUMOS14/",
    citation="Jiang et al., THUMOS Challenge: Action Recognition with a Large Number of Classes, 2014",
    sha256="97fd1147641c5fde4454bd8db7fc556f72d649d45cd859ecf47cda3877640b97", size_bytes=4740030199, fetch="manual",
    terms="Inference only on the 212 test videos' features; never redistributed. The ActionFormer authors publish "
          "md5 375f76ffbf7447af1035e694971ec9b2.",
    steps="Download thumos.tar.gz from the Google Drive link above (`pip install gdown`, then `gdown 1zt2eoldshf99vJMDuu8jqxda55dCyhZP`) "
          "or from the Box link in the ActionFormer README (https://uwmadison.box.com/s/glpuxadymf3gd01m1cj6g5c3bn39qbgr).",
    unpack="tar.gz",
))
add(Source(
    id="thumos14-actionformer-checkpoint", name="ActionFormer THUMOS14 checkpoint (thumos_pretrained.tar.gz)",
    version="ActionFormer release", kind="checkpoint",
    url="https://drive.google.com/file/d/1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY/view", filename="thumos_pretrained.tar.gz",
    license="MIT", license_url="https://github.com/happyharrycn/actionformer_release/blob/main/LICENSE",
    citation="Zhang, Wu, Li, ActionFormer: Localizing Moments of Actions with Transformers, ECCV 2022",
    sha256="e028f7e487713d0c68f0515ba9bdafda0ed05fc1271b9999ea995652b034c929", size_bytes=432747295, fetch="manual",
    terms="The checkpoint's own license is not stated separately; the code repository is MIT.",
    steps="Download thumos_pretrained.tar.gz from the Google Drive link above (`gdown 1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY`).",
    unpack="tar.gz",
))
add(Source(
    id="monai-lung-nodule-bundle", name="MONAI lung_nodule_ct_detection bundle (3D RetinaNet)", version="0.6.9",
    kind="model", url="https://huggingface.co/MONAI/lung_nodule_ct_detection", filename="lung_nodule_ct_detection/models/model.pt",
    license="Apache-2.0", license_url="https://huggingface.co/MONAI/lung_nodule_ct_detection/blob/main/LICENSE",
    citation=("Baumgartner et al., nnDetection / MONAI detection tutorial; bundle by the MONAI Consortium "
              "(https://github.com/Project-MONAI/model-zoo)"),
    sha256="b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01", size_bytes=83709381, fetch="manual",
    terms="Trained on LUNA16 fold 0; the validation scans used by the benchmark were not training data. The sha256 "
          "is that of models/model.pt (md5 b2e732a7c2786e2f8398fa45293b1e73).",
    steps="`pip install monai` (see requirements-bench.txt), then `python -m monai.bundle download lung_nodule_ct_detection "
          "--version 0.6.9 --bundle_dir <the directory below>`.",
))

_DENSE16 = (
    "0000295_02000_d_0000031", "0000295_02400_d_0000033", "0000295_01800_d_0000030", "0000295_01000_d_0000026",
    "0000291_03201_d_0000884", "0000295_01200_d_0000027", "0000295_01400_d_0000028", "0000295_02900_d_0000034",
    "0000291_01201_d_0000874", "0000291_05201_d_0000893", "0000295_02200_d_0000032", "0000295_00600_d_0000024",
    "0000291_03801_d_0000887", "0000291_03401_d_0000885", "0000296_01001_d_0000040", "0000291_00001_d_0000868",
)  # the 16 densest 1360x765 images of VisDrone2019-DET-val by annotation count, densest first

add(Source(
    id="visdrone-mosaic-2x2", name="2x2 mosaic of the 4 densest VisDrone val images (2720x1530)", version="1",
    kind="derived", url="", license="as visdrone-det-val", license_url="https://github.com/VisDrone/VisDrone-Dataset",
    citation="", sha256="", size_bytes=0, fetch="auto",
    recipe=Recipe(sources=("visdrone-det-val",), builder="benchmarks.harness.builders:mosaic", key_libs=("Pillow",),
                  spec={"source": "visdrone-det-val", "rows": 2, "cols": 2, "images": list(_DENSE16[:4]),
                        "out": "mosaic.jpg"}),
))
add(Source(
    id="visdrone-mosaic-4x4", name="4x4 mosaic of the 16 densest VisDrone val images (5440x3060)", version="1",
    kind="derived", url="", license="as visdrone-det-val", license_url="https://github.com/VisDrone/VisDrone-Dataset",
    citation="", sha256="", size_bytes=0, fetch="auto",
    recipe=Recipe(sources=("visdrone-det-val",), builder="benchmarks.harness.builders:mosaic", key_libs=("Pillow",),
                  spec={"source": "visdrone-det-val", "rows": 4, "cols": 4, "images": list(_DENSE16),
                        "out": "mosaic.jpg"}),
))

# The five images of the day 2 / v0.1 benchmarks: the densest 1360x765 image (341 annotated objects), the densest
# 1920x1080 image (190), the median-density image (68), and the 2x2 and 4x4 mosaics above (the gate images first).
VISDRONE_IMAGES = (
    {"source": "visdrone-det-val", "stem": "0000295_02000_d_0000031"},
    {"source": "visdrone-mosaic-2x2", "stem": "visdrone_mosaic_2x2"},
    {"source": "visdrone-det-val", "stem": "0000333_02157_d_0000012"},
    {"source": "visdrone-det-val", "stem": "0000129_02411_d_0000138"},
    {"source": "visdrone-mosaic-4x4", "stem": "visdrone_mosaic_4x4"},
)

add(Source(
    id="visdrone-captures", name="Raw per-tile outputs of visdrone-yolo26n on the five VisDrone images", version="1",
    kind="derived", url="", license="as visdrone-det-val and visdrone-yolo26n (AGPL-3.0)",
    license_url="https://huggingface.co/dronefreak/visdrone-yolo26n", citation="", sha256="", size_bytes=0,
    fetch="auto", terms="Derived from AGPL-3.0 weights and VisDrone images: built on demand, never committed.",
    recipe=Recipe(
        sources=("visdrone-det-val", "visdrone-yolo26n", "visdrone-mosaic-2x2", "visdrone-mosaic-4x4"),
        builder="benchmarks.harness.builders:captures", key_libs=("torch", "ultralytics", "sahi"), device=True,
        spec={"model": "visdrone-yolo26n", "images": [dict(e) for e in VISDRONE_IMAGES], "conf": 0.1,
              "image_size": 640, "slice_size": 512, "overlap": 0.2, "batch_size": 8},
    ),
))

add(Source(
    id="dota-captures", name="Raw per-tile oriented boxes of yolo26n-obb on DOTA8, its mosaics and the DOTA-v1.0 val split",
    version="1", kind="derived", url="", license="as dota8, dota-v1 (academic use only) and yolo26n-obb (AGPL-3.0)",
    license_url="https://captain-whu.github.io/DOTA/dataset.html", citation="", sha256="", size_bytes=0, fetch="auto",
    terms="Derived from DOTA images and AGPL-3.0 weights: built on demand (a few minutes on a GPU), never committed.",
    recipe=Recipe(
        sources=("dota8", "dota-v1", "yolo26n-obb"), builder="benchmarks.harness.dota:captures",
        key_libs=("torch", "ultralytics"), device=True,
        spec={"model": "yolo26n-obb", "tile": 512, "imgsz": 640, "conf": 0.1, "batch": 8},
    ),
))

add(Source(
    id="visdrone-val-ranking", name="Raw box counts of visdrone-yolo26n (imgsz 1280, conf 0.1) on every VisDrone val image",
    version="1", kind="derived", url="", license="as visdrone-det-val and visdrone-yolo26n (AGPL-3.0)",
    license_url="https://huggingface.co/dronefreak/visdrone-yolo26n", citation="", sha256="", size_bytes=0,
    fetch="auto", terms="Derived from AGPL-3.0 weights and VisDrone images: built on demand, never committed.",
    recipe=Recipe(sources=("visdrone-det-val", "visdrone-yolo26n"), builder="benchmarks.harness.builders:val_ranking",
                  key_libs=("torch", "ultralytics"), device=True,
                  spec={"source": "visdrone-det-val", "model": "visdrone-yolo26n", "imgsz": 1280, "conf": 0.1,
                        "max_det": 3000}),
))

add(Source(
    id="luna16-fold0-val", name="The 67 LUNA16 fold-0 validation scans of the MONAI split (mhd and raw)", version="1",
    kind="derived", url="", license="as luna16-subset0 (CC-BY-4.0)", license_url="https://creativecommons.org/licenses/by/4.0/",
    citation="", sha256="", size_bytes=0, fetch="auto", terms="Copied out of subset0 on demand (about 4 GB).",
    recipe=Recipe(sources=("luna16-subset0", "luna16-datasplit"), builder="benchmarks.harness.nd_models:luna_fold0_val"),
))
add(Source(
    id="luna16-ranking", name="Raw TTA box counts of the MONAI lung nodule detector on every fold-0 scan", version="1",
    kind="derived", url="", license="as luna16-subset0 (CC-BY-4.0) and the MONAI bundle (Apache-2.0)",
    license_url="https://creativecommons.org/licenses/by/4.0/", citation="", sha256="", size_bytes=0, fetch="auto",
    terms="Built on demand on a GPU (four passes over 67 scans).",
    recipe=Recipe(sources=("monai-lung-nodule-bundle", "luna16-fold0-val", "luna16-datasplit"),
                  builder="benchmarks.harness.nd_models:luna_ranking", key_libs=("torch", "monai"), device=True),
))

add(Source(
    id="rtmlib-wheel", name="rtmlib 0.0.16 (wheel, read as a reference, never installed)", version="0.0.16", kind="code",
    url="https://files.pythonhosted.org/packages/2f/e5/458732286f895e154a1ee1c371904238063d35698a155e41ecc4fd2f64f0/"
        "rtmlib-0.0.16-py3-none-any.whl",
    license="Apache-2.0", license_url="https://github.com/Tau-J/rtmlib/blob/main/LICENSE",
    citation="Tau-J, rtmlib (https://github.com/Tau-J/rtmlib)",
    sha256="ba932b25f7d264d7ec4837545c5e7c392001f48b53e22e514cb1497882389eaa", size_bytes=69585, fetch="auto",
    terms="Only downloaded and read: rtmlib needs opencv-contrib-python and onnxruntime, which conflict with the pinned "
          "tools (benchmarks/harness/rtmlib_reference.py loads the few modules it needs from the wheel).",
))
