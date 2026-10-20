"""[실험] DINOv2 FastFlow 학습 + 3자 비교 (PatchCore / FastFlow-resnet / FastFlow-DINOv2).

DINOv2 FastFlow는 커스텀 모델(fastflow_dino.DinoFastflowModel)을 anomalib Fastflow 라이트닝
모듈의 .model 자리에 끼워 학습한다. 학습 후 메모리에 있는 모델로 바로 평가하고,
PatchCore·FastFlow-resnet는 저장된 체크포인트를 불러 같은 조건으로 평가한다.

사용법: conda activate ai 후 python scripts/experiments/exp_fastflow_dino_and_compare.py
"""
import csv
import importlib.util as il
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as T
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Fastflow, Patchcore
from anomalib.pre_processing.pre_processor import PreProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, LATEST_CKPT, LOGS_DIR, PROJECT_ROOT, RESULTS_ROOT, VIDEOS, zone_crop_dir
from fastflow_dino import DinoFastflowModel
from lightning.pytorch.callbacks import Callback
from zone_utils import crop_zone, load_zone_rotated

PROGRESS = LOGS_DIR / "dino_progress.txt"


class EpochLogger(Callback):
    """에폭마다 진행을 파일에 기록(conda stdout 버퍼링과 무관하게 모니터링 가능)."""

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time()
        PROGRESS.write_text(f"학습 시작 max_epochs={trainer.max_epochs}\n", encoding="utf-8")

    def on_train_epoch_end(self, trainer, pl_module):
        el = (time.time() - self.t0) / 60
        loss = trainer.callback_metrics.get("train_loss") or trainer.callback_metrics.get("loss")
        with open(PROGRESS, "a", encoding="utf-8") as f:
            f.write(f"epoch {trainer.current_epoch + 1}/{trainer.max_epochs}  "
                    f"경과 {el:.1f}분  loss={loss}\n")

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

IMG_SIZE = 518          # DINOv2 patch14 배수 (PatchCore와 동일)
MAX_EPOCHS = 150        # 50에폭에서 loss 여전히 하락 → 상향
WINDOW_SEC = 5
CALIB_PCT = 99.5        # 프레임 임계값: 학습-정상 점수의 이 백분위 (one-class, 누수 없음)
TARGET_ZONE = "BC_detect"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
DATA_ROOT = zone_crop_dir(TARGET_ZONE)
device = "cuda" if torch.cuda.is_available() else "cpu"


def hms(s):
    h, m, sec = s.split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def load_events(session):
    ev = []
    with open(CUT_EVENTS[session], encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("event_id"):
                ev.append((r["event_id"], hms(r["timestamp_hms"])))
    ev.sort(key=lambda e: e[1])
    return ev


def calibrate_threshold(model, n=300, pct=CALIB_PCT):
    """학습-정상 crop 점수의 상위 백분위를 프레임 임계값으로. 정상 데이터만 사용(누수 없음)."""
    import random
    files = sorted((DATA_ROOT / "normal").iterdir())
    random.Random(0).shuffle(files)
    scores = []
    for p in files[:n]:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        x = frame_to_tensor(img, device)
        with torch.no_grad():
            out = model.post_processor(model.model(model.pre_processor.transform(x)))
        scores.append(out.pred_score.item())
    thr = float(np.percentile(scores, pct))
    print(f"  보정 임계값(정상 {len(scores)}장 {pct}%): {thr:.4f}", flush=True)
    return thr


def eval_model(model, zone_rot, thr):
    rows = []
    for session in ["video2", "video3"]:
        truth = TRUTH[session]
        events = load_events(session)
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
                    a = np.array(scores)
                    rows.append({"sess": session, "ev": active[0],
                                 "gt": "이상" if active[0] in truth else "정상",
                                 "persist": float((a >= thr).mean()), "max": float(a.max())})
                    ei += 1; active = None
            fi += 1
        cap.release()
    return rows, thr


def report(name, rows, thr):
    def sep(key):
        pos = [r[key] for r in rows if r["gt"] == "이상"]
        neg = [r[key] for r in rows if r["gt"] == "정상"]
        return min(pos), max(neg), min(pos) - max(neg)
    print(f"\n===== {name} (프레임 임계값 {thr:.3f}) =====")
    for key, label in [("persist", "persistence"), ("max", "max_score")]:
        lo, hi, gap = sep(key)
        print(f"  [{label:11}] 이상최소={lo:.3f}  정상최대={hi:.3f}  분리폭={gap:+.3f}  "
              f"{'완전분리 O' if gap > 0 else '겹침 X'}")
    print("  이상:", "  ".join(f"{r['sess'][-1]}ev{r['ev']}(p={r['persist']:.2f},m={r['max']:.2f})"
                              for r in rows if r["gt"] == "이상"))


def train_dino_fastflow():
    transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)),
                           T.ToDtype(torch.float32, scale=True),
                           T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    pre = PreProcessor(transform=transform)
    # 라이트닝 래퍼를 만든 뒤 .model을 DINOv2 버전으로 교체
    model = Fastflow(backbone="wide_resnet50_2", pre_trained=True, pre_processor=pre)
    model.model = DinoFastflowModel(input_size=(IMG_SIZE, IMG_SIZE))
    print(f"DINOv2 FastFlow 학습: img={IMG_SIZE}, epochs={MAX_EPOCHS}", flush=True)

    dm = Folder(name="bc_detect_ff_dino", root=str(DATA_ROOT), normal_dir="normal",
                train_batch_size=8, eval_batch_size=8, num_workers=4, seed=42)
    engine = Engine(accelerator="gpu", devices=1, max_epochs=MAX_EPOCHS,
                    default_root_dir=str(RESULTS_ROOT / "experiments" / "fastflow_dino"),
                    enable_progress_bar=False, num_sanity_val_steps=0,
                    limit_val_batches=0.0, check_val_every_n_epoch=10**9,
                    callbacks=[EpochLogger()])
    engine.fit(datamodule=dm, model=model)
    print("DINOv2 FastFlow 학습 완료", flush=True)
    return model.eval().to(device)


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    results = []

    # 1) DINOv2 FastFlow: 학습 → 보정 → 평가 (같은 one-class 임계값 방식)
    dino = train_dino_fastflow()
    print("[FastFlow+DINOv2] 임계값 보정...", flush=True)
    thr = calibrate_threshold(dino)
    results.append(("FastFlow + DINOv2 (518, 흐름학습)", *eval_model(dino, zone_rot, thr)))
    del dino; torch.cuda.empty_cache()

    # 2) PatchCore (기존 체크포인트) — 동일한 보정 방식 적용해 공정 비교
    if LATEST_CKPT.exists():
        pc = Patchcore.load_from_checkpoint(str(LATEST_CKPT), map_location=device, weights_only=False).eval().to(device)
        print("[PatchCore] 임계값 보정...", flush=True)
        thr_pc = calibrate_threshold(pc)
        results.append(("PatchCore + DINOv2 (518, memory bank)", *eval_model(pc, zone_rot, thr_pc)))
        del pc; torch.cuda.empty_cache()

    print("\n\n########## 비교 (같은 one-class 보정 임계값) ##########")
    for name, rows, thr in results:
        report(name, rows, thr)
    print("\n분리폭(+)이 클수록 정상/이상을 여유있게 가른다. ev11(작은 잔재) 주목.")


if __name__ == "__main__":
    main()
