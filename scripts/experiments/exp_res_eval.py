"""[실험] 200장 해상도 모델(518/1036)이 ev11(및 다른 이상)을 이상으로 잡는지 실측.

video2+video3 전체 이벤트를 2초 윈도우로 돌려 이벤트별 persistence·max_score를 구하고,
이상(정답) vs 정상의 분리를 본다. 임계값은 두 모델 스케일이 다르므로 고정하지 않고
'정상 최대'와 '이상 최소'의 분리폭으로 판단(양수면 어떤 임계값으로든 완전 분리 가능).
"""
import csv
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
from config import CUT_EVENTS, PROJECT_ROOT, RESULTS_ROOT, VIDEOS
from timm.layers import resample_abs_pos_embed
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
RES_TEST = RESULTS_ROOT / "experiments" / "res_test"
TARGET_ZONE = "BC_detect"
WINDOW_SEC = 2
FPS = 30.0
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
device = "cuda" if torch.cuda.is_available() else "cpu"


def hms(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def load_model(img_size):
    tf = T.Compose([T.Resize((img_size, img_size)), T.ToDtype(torch.float32, scale=True),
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
                                   num_prefix_tokens=vit.num_prefix_tokens), requires_grad=False)
    ckpt = torch.load(str(RES_TEST / f"img{img_size}" / "model.ckpt"),
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False, assign=True)
    return model.to(device).eval()


def eval_events(model, zone_rot, thr):
    rows = []
    for session in ["video2", "video3"]:
        truth = TRUTH[session]
        events = []
        with open(CUT_EVENTS[session], encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("event_id"):
                    events.append((r["event_id"], hms(r["timestamp_hms"])))
        events.sort(key=lambda e: e[1])
        cap = cv2.VideoCapture(str(VIDEOS[session]))
        maxend = int(round(events[-1][1] * FPS)) + int(WINDOW_SEC * FPS)
        ei, active, scores, end, fi = 0, None, [], 0, 0
        while fi <= maxend:
            ok, frame = cap.read()
            if not ok:
                break
            if active is None and ei < len(events) and fi >= round(events[ei][1] * FPS):
                active, scores = events[ei], []
                end = round(events[ei][1] * FPS) + int(WINDOW_SEC * FPS)
            if active is not None:
                if fi < end:
                    x = frame_to_tensor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot), device)
                    with torch.no_grad():
                        out = model.post_processor(model.model(model.pre_processor.transform(x)))
                    scores.append(out.pred_score.item())
                else:
                    a = np.array(scores)
                    rows.append({"sess": session[-1], "ev": active[0],
                                 "gt": "이상" if active[0] in truth else "정상",
                                 "persist": float((a >= thr).mean()), "max": float(a.max())})
                    ei += 1; active = None
            fi += 1
        cap.release()
    return rows


def calibrate(model, img_size):
    """학습에 쓴 200장 정상 crop 점수의 99.5%를 프레임 임계값으로."""
    import random
    files = sorted((RES_TEST / "subset" / "n200" / "normal").iterdir())
    random.Random(0).shuffle(files)
    sc = []
    for p in files[:150]:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        x = frame_to_tensor(img, device)
        with torch.no_grad():
            out = model.post_processor(model.model(model.pre_processor.transform(x)))
        sc.append(out.pred_score.item())
    return float(np.percentile(sc, 99.5))


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    for img_size in [518, 1036]:
        model = load_model(img_size)
        thr = calibrate(model, img_size)
        rows = eval_events(model, zone_rot, thr)
        print(f"\n===== IMG_SIZE={img_size}  (프레임 임계값 {thr:.3f}) =====")
        print(" 이상 이벤트:")
        for r in rows:
            if r["gt"] == "이상":
                print(f"   video{r['sess']} ev{r['ev']:>2}: persist={r['persist']:.2f}  max={r['max']:.3f}")
        for key in ["persist", "max"]:
            pos = [r[key] for r in rows if r["gt"] == "이상"]
            neg = [r[key] for r in rows if r["gt"] == "정상"]
            gap = min(pos) - max(neg)
            print(f"  [{key:8}] 이상최소={min(pos):.3f}  정상최대={max(neg):.3f}  분리폭={gap:+.3f}  "
                  f"{'완전분리 O' if gap > 0 else '겹침 X'}")
        # ev11 개별
        ev11 = next((r for r in rows if r["sess"] == "3" and r["ev"] == "11"), None)
        worst_neg = max((r for r in rows if r["gt"] == "정상"), key=lambda r: r["max"])
        print(f"  ev11: persist={ev11['persist']:.2f} max={ev11['max']:.3f} | "
              f"최고오탐후보 video{worst_neg['sess']} ev{worst_neg['ev']} max={worst_neg['max']:.3f}")
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
