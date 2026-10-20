"""[진단] 해상도 실험 두 모델(200@518, 200@1036)로 ev11의 '동일 프레임' heatmap 비교.

같은 프레임(기저/peak)을 두 해상도 모델에 각각 통과시켜 anomaly map을 나란히 저장한다.
데이터·레이어 고정, 해상도만 다르므로 노치 핫스팟 강화 여부 = 순수 해상도 효과.

사용법: python scripts/experiments/exp_ev11_heatmap_res.py
"""
import importlib.util as il
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as T
from anomalib.models import Patchcore
from anomalib.pre_processing.pre_processor import PreProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import LOGS_DIR, PROJECT_ROOT, RESULTS_ROOT, VIDEOS
from timm.layers import resample_abs_pos_embed
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor
make_jet_lut = _demo.make_jet_lut
build_visualization_gpu = _demo.build_visualization_gpu

SESSION = "video3"
TARGET_ZONE = "BC_detect"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
RES_TEST = RESULTS_ROOT / "experiments" / "res_test"
# 앞서 870모델에서 확인한 관심 프레임: 기저(22110), peak 부근(22158, 22160)
FRAMES = [22110, 22158, 22160]
OUT_DIR = LOGS_DIR / "ev11_res"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(img_size):
    tf = T.Compose([T.Resize((img_size, img_size)),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    model = Patchcore(backbone=BACKBONE, layers=LAYERS, pre_trained=True,
                      pre_processor=PreProcessor(transform=tf))
    if img_size != 518:
        grid = img_size // 14
        vit = model.model.feature_extractor.feature_extractor.model
        for mod in model.modules():
            if hasattr(mod, "strict_img_size"):
                mod.strict_img_size = False
        vit.pos_embed = torch.nn.Parameter(
            resample_abs_pos_embed(vit.pos_embed, new_size=(grid, grid),
                                   num_prefix_tokens=vit.num_prefix_tokens),
            requires_grad=False)
    ckpt = torch.load(str(RES_TEST / f"img{img_size}" / "model.ckpt"),
                      map_location="cpu", weights_only=False)
    # assign=True: memory_bank(빈 버퍼->N) / pos_embed 등 크기 달라도 그대로 대입
    model.load_state_dict(ckpt["state_dict"], strict=False, assign=True)
    model = model.to(device).eval()
    print(f"  img{img_size} 로드: memory_bank={tuple(model.model.memory_bank.shape)}", flush=True)
    return model


def collect_frames(zone_rot):
    """관심 프레임의 crop(BGR)을 순차 디코딩으로 수집."""
    want = set(FRAMES)
    got = {}
    cap = cv2.VideoCapture(str(VIDEOS[SESSION]))
    fi = 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in want:
            got[fi] = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
            want.discard(fi)
        fi += 1
    cap.release()
    return got


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zone_rot = load_zone_rotated(TARGET_ZONE)
    lut = make_jet_lut(device)
    crops = collect_frames(zone_rot)
    print(f"관심 프레임 수집: {sorted(crops)}", flush=True)

    for img_size in [518, 1036]:
        print(f"\n=== IMG_SIZE={img_size} ===", flush=True)
        model = load_model(img_size)
        for fi in FRAMES:
            crop = crops.get(fi)
            if crop is None:
                continue
            x = frame_to_tensor(crop, device)
            with torch.no_grad():
                out = model.post_processor(model.model(model.pre_processor.transform(x)))
            score = out.pred_score.item()
            vis = build_visualization_gpu(x, out, lut)
            fname = f"res{img_size}_f{fi}_score{score:.3f}.png"
            cv2.imwrite(str(OUT_DIR / fname), vis)
            print(f"  f{fi}: score={score:.4f}  -> {fname}", flush=True)
        del model; torch.cuda.empty_cache()

    print(f"\n출력: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
