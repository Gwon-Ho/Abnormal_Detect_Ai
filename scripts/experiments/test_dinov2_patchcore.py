"""anomalib PatchCore의 backbone을 DINOv2로 교체했을 때 feature extraction이 되는지 확인
(정상 데이터셋이 아직 없어 fit()은 하지 않고, feature extractor 단계까지만 검증)
"""
import sys
from pathlib import Path

import torch
import torchvision.transforms.v2 as T
from PIL import Image

from anomalib.models import Patchcore

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import ZONE_REFERENCE_IMAGE

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
IMAGE_PATH = ZONE_REFERENCE_IMAGE
IMAGE_SIZE = (518, 518)  # DINOv2 patch14 기준, 14의 배수


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = Patchcore(backbone=BACKBONE, layers=LAYERS, pre_trained=True)
    feature_extractor = model.model.feature_extractor.to(device).eval()
    print(f"backbone: {BACKBONE}, layers: {LAYERS}")
    print(f"feature_extractor out_dims: {feature_extractor.out_dims}")

    transform = T.Compose([
        T.ToImage(),
        T.Resize(IMAGE_SIZE),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img = Image.open(IMAGE_PATH).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = feature_extractor(x)

    print(f"input: {tuple(x.shape)}")
    for name, feat in features.items():
        print(f"  {name}: {tuple(feat.shape)}")

    print("\nPatchCore + DINOv2 backbone 호환 확인 완료 (fit()은 정상 데이터셋 확보 후 진행)")


if __name__ == "__main__":
    main()
