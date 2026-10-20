"""DINOv2 백본 단독 로드 및 feature extraction 테스트"""
import sys
import time
from pathlib import Path

import timm
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import ZONE_REFERENCE_IMAGE

BACKBONE = "vit_small_patch14_dinov2.lvd142m"  # small(384d)/base(768d)/large(1024d)/giant(1536d)
IMAGE_PATH = ZONE_REFERENCE_IMAGE


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    print(f"loading backbone: {BACKBONE}")
    t0 = time.time()
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).to(device).eval()
    print(f"loaded in {time.time() - t0:.1f}s")

    cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**cfg)
    print(f"input size: {cfg['input_size']}")

    img = Image.open(IMAGE_PATH).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        t0 = time.time()
        feat = model(x)  # CLS token embedding (num_classes=0 -> pooled feature)
        torch.cuda.synchronize() if device == "cuda" else None
        dt = time.time() - t0

    print(f"input tensor: {tuple(x.shape)}")
    print(f"output embedding: {tuple(feat.shape)}")
    print(f"inference time: {dt * 1000:.1f} ms")


if __name__ == "__main__":
    main()
