"""[비교] PatchCore(1036)를 진짜 미학습 세션 d01_0602에 평가 — 판별분류와 동일 조건."""
import csv
import importlib.util as il
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import LABELS_DIR, POST_FRAMES, PROJECT_ROOT, RESULTS_ROOT, VIDEOS
from patchcore_loader import load_patchcore
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor

TARGET_ZONE = "BC_detect"
CSV = str(LABELS_DIR / "cut_events_D01_20040101060231_auto.csv")
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_events():
    ev = []
    with open(CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("frame_idx"):
                continue
            zones = {z.strip() for z in (r.get("zone") or "").split(",") if z.strip()}
            if "BC_detect" in zones:
                kind = "이상"
            elif zones:
                continue
            else:
                kind = "정상"
            ev.append((r["event_id"], int(r["frame_idx"]), kind))
    ev.sort(key=lambda e: e[1])
    return ev


def main():
    model, img = load_patchcore(str(RESULTS_ROOT / "model_1036.ckpt"), device)
    thr = model.post_processor.normalized_image_threshold.item()
    zone_rot = load_zone_rotated(TARGET_ZONE)
    events = load_events()
    print(f"PatchCore IMG={img}, 프레임임계 {thr:.2f}. d01_0602 {len(events)}개(이상 "
          f"{sum(k=='이상' for _,_,k in events)}개) 미학습 세션\n", flush=True)

    cap = cv2.VideoCapture(str(VIDEOS["d01_0602"]))
    fi, rows = 0, []
    for eid, start, kind in events:
        while fi < start:
            if not cap.grab():
                break
            fi += 1
        scores = []
        for _ in range(POST_FRAMES):
            ok, frame = cap.read()
            if not ok:
                break
            x = frame_to_tensor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot), device)
            with torch.no_grad():
                out = model.post_processor(model.model(model.pre_processor.transform(x)))
            scores.append(out.pred_score.item())
            fi += 1
        if not scores:
            continue
        a = np.array(scores)
        rows.append({"ev": eid, "gt": kind, "persist": float((a >= thr).mean()), "max": float(a.max())})
    cap.release()

    print(f"{'이벤트':>8} {'정답':>4} {'persist':>8} {'max':>7}")
    for r in sorted(rows, key=lambda r: (r["gt"], -r["persist"])):
        mark = " <<<" if r["gt"] == "이상" else ""
        print(f"  ev{r['ev']:>3} {r['gt']:>4} {r['persist']:8.2f} {r['max']:7.3f}{mark}")
    for key in ["persist", "max"]:
        pos = [r[key] for r in rows if r["gt"] == "이상"]
        neg = [r[key] for r in rows if r["gt"] == "정상"]
        if pos and neg:
            gap = min(pos) - max(neg)
            print(f"\n[{key}] 이상최소={min(pos):.3f} 정상최대={max(neg):.3f} "
                  f"분리폭={gap:+.3f} {'완전분리 O' if gap > 0 else '겹침 X'}")


if __name__ == "__main__":
    main()
