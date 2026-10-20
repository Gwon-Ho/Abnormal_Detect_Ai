"""[진단] 870 PatchCore 모델로 video3 event11(미묘하게 틀어진 잔재)의 heatmap을 눈으로 확인.

절단완료(event11) 시점부터 2초 윈도우의 프레임별 anomaly score를 뽑고,
peak score 프레임과 그 주변 프레임의 [원본|heatmap|pred_mask] 3분할 시각화를 저장한다.
목적: 틀어진 지점에 약하게라도 핫스팟이 뜨는지, 즉 1036 해상도로 강화할 여지가 있는지 판단.
"""
import csv
import importlib.util as il
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from anomalib.models import Patchcore
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, LATEST_CKPT, LOGS_DIR, PROJECT_ROOT, VIDEOS
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = il.module_from_spec(_spec); _spec.loader.exec_module(_demo)
frame_to_tensor = _demo.frame_to_tensor
make_jet_lut = _demo.make_jet_lut
build_visualization_gpu = _demo.build_visualization_gpu

SESSION = "video3"
EVENT_ID = "11"
WINDOW_SEC = 2
TARGET_ZONE = "BC_detect"
FPS = 30.0
OUT_DIR = LOGS_DIR / "ev11_heatmap"
device = "cuda" if torch.cuda.is_available() else "cpu"


def hms(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zone_rot = load_zone_rotated(TARGET_ZONE)
    lut = make_jet_lut(device)

    # event11 시각 찾기
    t_event = None
    with open(CUT_EVENTS[SESSION], encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("event_id") == EVENT_ID:
                t_event = hms(r["timestamp_hms"]); break
    assert t_event is not None, "event11 없음"
    f_start = int(round(t_event * FPS))
    f_end = f_start + int(WINDOW_SEC * FPS)
    print(f"event11 @ {t_event:.2f}s  프레임 {f_start}~{f_end}", flush=True)

    model = Patchcore.load_from_checkpoint(str(LATEST_CKPT), map_location=device,
                                           weights_only=False).eval().to(device)

    # 순차 디코딩(seek 금지)으로 윈도우 프레임 수집·추론
    cap = cv2.VideoCapture(str(VIDEOS[SESSION]))
    fi = 0
    frames = []  # (fi, score, x_tensor, out)
    while fi <= f_end:
        ok, frame = cap.read()
        if not ok:
            break
        if f_start <= fi <= f_end:
            crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
            x = frame_to_tensor(crop, device)
            with torch.no_grad():
                out = model.model(model.pre_processor.transform(x))
                out = model.post_processor(out)
            score = out.pred_score.item()
            frames.append((fi, score, x, out))
            print(f"  frame {fi} (t={fi/FPS:.2f}s)  score={score:.4f}", flush=True)
        fi += 1
    cap.release()

    if not frames:
        print("윈도우 프레임 없음"); return

    scores = [s for _, s, _, _ in frames]
    peak_i = int(np.argmax(scores))
    print(f"\npeak: frame {frames[peak_i][0]}  score={scores[peak_i]:.4f}", flush=True)
    print(f"윈도우 score  min={min(scores):.4f}  max={max(scores):.4f}  mean={np.mean(scores):.4f}", flush=True)

    # peak 및 주변(±2) 저장 + 윈도우 첫 프레임(직후)도
    idxs = sorted(set([0, peak_i - 2, peak_i - 1, peak_i, peak_i + 1, peak_i + 2, len(frames) - 1]))
    for i in idxs:
        if 0 <= i < len(frames):
            fi_, sc, x, out = frames[i]
            vis = build_visualization_gpu(x, out, lut)
            tag = "PEAK" if i == peak_i else f"i{i}"
            fname = f"ev11_{tag}_f{fi_}_score{sc:.3f}.png"
            cv2.imwrite(str(OUT_DIR / fname), vis)
            print(f"  저장: {fname}", flush=True)

    print(f"\n출력 폴더: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
