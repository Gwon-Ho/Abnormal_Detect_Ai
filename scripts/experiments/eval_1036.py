"""[검증] 1036 모델을 held-out(video2+video3)에서 10프레임 창으로 평가 — 임계값 재보정용.

이벤트별 raw persistence(이상프레임 비율)·max_score를 뽑아 정상/이상 분리 분포를 본다.
PERSISTENCE_THRESHOLD를 이 분포로 정한다. 프레임-이상 판정은 모델 정규화 임계값 사용.

사용법: python scripts/experiments/eval_1036.py [체크포인트경로]  (기본 results/model_1036.ckpt)
"""
import csv
import importlib.util as il
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, POST_FRAMES, PROJECT_ROOT, RESULTS_ROOT, VIDEOS
from patchcore_loader import load_patchcore
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

TARGET_ZONE = "BC_detect"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
device = "cuda" if torch.cuda.is_available() else "cpu"


def hms(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS_ROOT / "model_1036.ckpt")
    print(f"체크포인트: {ckpt}")
    model, img_size = load_patchcore(ckpt, device)
    thr = model.post_processor.normalized_image_threshold.item()
    zone_rot = load_zone_rotated(TARGET_ZONE)
    print(f"IMG_SIZE={img_size}, 프레임 이상 임계값(정규화)={thr:.3f}, 관찰창={POST_FRAMES}프레임\n")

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
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        maxend = int(round(events[-1][1] * fps)) + POST_FRAMES + 2
        ei, active, scores, end, fi = 0, None, [], 0, 0
        while fi <= maxend:
            ok, frame = cap.read()
            if not ok:
                break
            if active is None and ei < len(events) and fi >= round(events[ei][1] * fps):
                active, scores = events[ei], []
                end = round(events[ei][1] * fps) + POST_FRAMES
            if active is not None:
                if fi < end:
                    x = frame_to_tensor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot), device)
                    with torch.no_grad():
                        out = model.post_processor(model.model(model.pre_processor.transform(x)))
                    scores.append(out.pred_score.item())
                else:
                    a = np.array(scores)
                    rows.append({"s": session[-1], "ev": active[0],
                                 "gt": "이상" if active[0] in truth else "정상",
                                 "persist": float((a >= thr).mean()), "max": float(a.max())})
                    ei += 1; active = None
            fi += 1
        cap.release()

    print(f"{'이벤트':>10} {'정답':>4} {'persist':>8} {'max':>7}")
    for r in sorted(rows, key=lambda r: (r["gt"], -r["persist"])):
        mark = " <<<" if r["gt"] == "이상" else ""
        print(f"  v{r['s']} ev{r['ev']:>3} {r['gt']:>4} {r['persist']:8.2f} {r['max']:7.3f}{mark}")

    for key in ["persist", "max"]:
        pos = [r[key] for r in rows if r["gt"] == "이상"]
        neg = [r[key] for r in rows if r["gt"] == "정상"]
        gap = min(pos) - max(neg)
        print(f"\n[{key}] 이상최소={min(pos):.3f}  정상최대={max(neg):.3f}  "
              f"분리폭={gap:+.3f}  {'완전분리 O' if gap > 0 else '겹침 X'}")
    print(f"\n권장 PERSISTENCE_THRESHOLD: 위 persist의 (정상최대, 이상최소] 사이 값")


if __name__ == "__main__":
    main()
