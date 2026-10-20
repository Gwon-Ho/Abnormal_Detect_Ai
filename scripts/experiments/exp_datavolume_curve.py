"""[실험] FastFlow-DINOv2의 데이터량 N별 성능 곡선.

정상 crop을 N=200/400/600/870으로 샘플링해 각각 학습(50에폭)하고, held-out(video2+video3)에서
max_score 분리폭(이상 최소 - 정상 최대)을 측정한다. N이 커질 때 분리폭이 넓어지는 '기울기'로
"데이터가 많아지면 FastFlow가 좋아지는가"를 본다. PatchCore N=870 결과는 기준선으로 병기.

결과는 logs/datavolume_curve.txt에 누적 기록(중간에 끊겨도 진행분 보존).
"""
import csv
import importlib.util as il
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as T
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Fastflow
from anomalib.pre_processing.pre_processor import PreProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, LOGS_DIR, PROJECT_ROOT, RESULTS_ROOT, VIDEOS, zone_crop_dir
from fastflow_dino import DinoFastflowModel
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

IMG_SIZE = 518
EPOCHS = 50
N_LIST = [200, 400, 600, 870]
WINDOW_SEC = 5
TARGET_ZONE = "BC_detect"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
DATA_ROOT = zone_crop_dir(TARGET_ZONE)
OUT = LOGS_DIR / "datavolume_curve.txt"
device = "cuda"


def hms(s):
    h, m, sec = s.split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def make_subset(n):
    """정상 crop에서 n장을 골라 임시 폴더(normal)에 심볼릭/복사 대신 목록으로 Folder 학습."""
    import shutil
    src = sorted((DATA_ROOT / "normal").iterdir())
    random.Random(42).shuffle(src)
    sub = RESULTS_ROOT / "experiments" / "subsets" / f"n{n}"
    normal = sub / "normal"
    if normal.exists():
        shutil.rmtree(sub)
    normal.mkdir(parents=True)
    for p in src[:n]:
        shutil.copy(p, normal / p.name)
    return sub


def train_fastflow(n):
    transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)),
                           T.ToDtype(torch.float32, scale=True),
                           T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    model = Fastflow(backbone="wide_resnet50_2", pre_trained=True, pre_processor=PreProcessor(transform=transform))
    model.model = DinoFastflowModel(input_size=(IMG_SIZE, IMG_SIZE))
    sub = make_subset(n)
    dm = Folder(name=f"ff_n{n}", root=str(sub), normal_dir="normal",
                train_batch_size=8, eval_batch_size=8, num_workers=4, seed=42)
    engine = Engine(accelerator="gpu", devices=1, max_epochs=EPOCHS,
                    default_root_dir=str(RESULTS_ROOT / "experiments" / "curve" / f"n{n}"),
                    enable_progress_bar=False, num_sanity_val_steps=0,
                    limit_val_batches=0.0, check_val_every_n_epoch=10**9)
    engine.fit(datamodule=dm, model=model)
    return model.eval().to(device)


def eval_separation(model, zone_rot):
    """held-out 이벤트별 max_score → (이상 최소, 정상 최대, 분리폭)."""
    rows = []
    for session in ["video2", "video3"]:
        truth = TRUTH[session]
        events = []
        with open(CUT_EVENTS[session], encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("event_id"):
                    events.append((r["event_id"], hms(r["timestamp_hms"])))
        events.sort(key=lambda e: e[1])
        fps = 30.0
        cap = cv2.VideoCapture(str(VIDEOS[session]))
        maxend = int(round(events[-1][1] * fps)) + int(WINDOW_SEC * fps)
        ei, active, scores, end, fi = 0, None, [], 0, 0
        while fi <= maxend:
            ok, frame = cap.read()
            if not ok:
                break
            if active is None and ei < len(events) and fi >= round(events[ei][1] * fps):
                active, scores = events[ei], []
                end = round(events[ei][1] * fps) + int(WINDOW_SEC * fps)
            if active is not None:
                if fi < end:
                    x = frame_to_tensor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot), device)
                    with torch.no_grad():
                        out = model.post_processor(model.model(model.pre_processor.transform(x)))
                    scores.append(out.pred_score.item())
                else:
                    rows.append(("이상" if active[0] in truth else "정상", max(scores)))
                    ei += 1; active = None
            fi += 1
        cap.release()
    pos = [m for g, m in rows if g == "이상"]
    neg = [m for g, m in rows if g == "정상"]
    return min(pos), max(neg), min(pos) - max(neg)


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    OUT.write_text("데이터량 곡선 (FastFlow-DINOv2, max_score 분리폭)\n"
                   "N\t분리폭\t이상최소\t정상최대\t학습분\n", encoding="utf-8")
    for n in N_LIST:
        t0 = time.time()
        print(f"\n=== N={n} 학습 시작 ===", flush=True)
        model = train_fastflow(n)
        lo, hi, gap = eval_separation(model, zone_rot)
        mins = (time.time() - t0) / 60
        line = f"{n}\t{gap:+.4f}\t{lo:.4f}\t{hi:.4f}\t{mins:.1f}"
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(f"N={n}: 분리폭={gap:+.4f} (이상최소 {lo:.3f}, 정상최대 {hi:.3f}), {mins:.1f}분", flush=True)
        del model; torch.cuda.empty_cache()

    print("\n=== 곡선 완료 ===", flush=True)
    print(OUT.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
