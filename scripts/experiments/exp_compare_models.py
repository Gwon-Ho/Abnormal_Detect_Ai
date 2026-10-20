"""[실험] PatchCore vs FastFlow를 같은 조건에서 나란히 평가.

같은 BC_detect crop, 같은 held-out 영상(video2·video3), 같은 윈도우로 두 모델의
이벤트별 점수를 뽑아, 정상/이상 분리력을 비교한다. 점수 스케일이 모델마다 다르므로
'분리 폭'(이상 최소 - 정상 최대)으로 공정하게 비교한다.

사용법: conda activate ai 후 python scripts/experiments/exp_compare_models.py
"""
import csv
import importlib.util as il
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from anomalib.models import Patchcore, Fastflow
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, LATEST_CKPT, PROJECT_ROOT, VIDEOS
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

WINDOW_SEC = 5   # 깨끗한 PatchCore 33/33 기준과 동일 조건
TARGET_ZONE = "BC_detect"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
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


def eval_model(model, zone_rot):
    """모델을 두 영상 전체에 돌려 이벤트별 (persistence, max) 반환."""
    thr = model.post_processor.normalized_image_threshold.item()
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


def separation(rows, key):
    pos = [r[key] for r in rows if r["gt"] == "이상"]
    neg = [r[key] for r in rows if r["gt"] == "정상"]
    return min(pos), max(neg), min(pos) - max(neg)


def report(name, rows, thr):
    print(f"\n===== {name} (프레임 임계값 {thr:.3f}) =====")
    for key, label in [("persist", "persistence"), ("max", "max_score")]:
        lo, hi, gap = separation(rows, key)
        mark = "완전분리 O" if gap > 0 else "겹침 X"
        print(f"  [{label:11}] 이상최소={lo:.3f}  정상최대={hi:.3f}  분리폭={gap:+.3f}  {mark}")
    print("  이상 이벤트:", "  ".join(f"{r['sess']}ev{r['ev']}(p={r['persist']:.2f},m={r['max']:.2f})"
                                    for r in rows if r["gt"] == "이상"))
    top_norm = sorted([r for r in rows if r["gt"] == "정상"], key=lambda r: -r["max"])[:3]
    print("  정상 상위3:", "  ".join(f"{r['sess']}ev{r['ev']}(p={r['persist']:.2f},m={r['max']:.2f})"
                                   for r in top_norm))


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)

    print("PatchCore 로드...", flush=True)
    pc = Patchcore.load_from_checkpoint(str(LATEST_CKPT), map_location=device, weights_only=False).eval().to(device)
    pc_rows, pc_thr = eval_model(pc, zone_rot)
    del pc; torch.cuda.empty_cache()

    ff_ckpts = list((PROJECT_ROOT / "results/experiments/fastflow").glob("**/model.ckpt"))
    if not ff_ckpts:
        print("FastFlow 체크포인트 없음 — 학습 먼저.")
        report("PatchCore (DINOv2, 518)", pc_rows, pc_thr)
        return
    ff_ck = max(ff_ckpts, key=lambda p: p.stat().st_mtime)
    print(f"FastFlow 로드: {ff_ck}", flush=True)
    ff = Fastflow.load_from_checkpoint(str(ff_ck), map_location=device, weights_only=False).eval().to(device)
    ff_rows, ff_thr = eval_model(ff, zone_rot)

    report("PatchCore (DINOv2, 518, memory bank)", pc_rows, pc_thr)
    report("FastFlow (wide_resnet50_2, 512, 정규화흐름)", ff_rows, ff_thr)
    print("\n분리폭이 클수록 정상/이상을 여유있게 가른다. 두 지표(persistence, max) 중 하나라도 완전분리면 임계값으로 판정 가능.")


if __name__ == "__main__":
    main()
