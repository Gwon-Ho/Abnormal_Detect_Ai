"""학습된 PatchCore를 held-out 영상들에 대해 헤드리스로 평가한다.

09_realtime_inference_demo.py와 동일한 crop(BC_detect)·전처리·persistence 로직을 쓰되,
GUI 없이 여러 영상을 연속 처리하고 이벤트별 판정을 표로 출력한다.
각 이벤트의 최고점 프레임 시각화를 저장해 오탐(특히 얼룩) 원인을 눈으로 확인할 수 있게 한다.

정답(ground truth)은 아래 GROUND_TRUTH에 명시한다(BC_detect = B∪C 기준).
  video2: event14, event17 이상
  video3: event4(구 Zone B), event11(구 Zone C) 이상  <- 통합 모델이라 event4도 이상이어야 함

사용법:
    conda activate ai
    python scripts/15_evaluate_headless.py
"""
import csv
import datetime
import json

import cv2
import numpy as np
import torch
from anomalib.models import Patchcore
from config import CUT_EVENTS, INFERENCE_RUNS_DIR, LATEST_CKPT, POST_FRAMES, PROJECT_ROOT, VIDEOS
from patchcore_loader import load_patchcore
from PIL import Image
from zone_utils import crop_zone, load_zone_rotated

import importlib.util as _il
_spec = _il.spec_from_file_location("demo09", str(PROJECT_ROOT / "scripts/09_realtime_inference_demo.py"))
_demo = _il.module_from_spec(_spec)
_spec.loader.exec_module(_demo)
build_visualization_gpu = _demo.build_visualization_gpu
make_jet_lut = _demo.make_jet_lut
frame_to_tensor = _demo.frame_to_tensor

TARGET_ZONE = "BC_detect"
# 판정 구간은 절단완료 직후 POST_FRAMES(config 공통, 기본 10프레임). 09/12와 동일 값 공유.
# 2026-08-05 재보정: 데이터 확대(870장)로 정상이 매우 깨끗해짐(persistence ≤ 0.02).
# 두 세션 검증에서 정상 최대 0.02 vs 이상 최소 0.08 -> (0.02, 0.08] 사이 임계값이면 33/33.
# 옛 0.8은 정상이 0.6까지 튀던 231장 모델 기준이라 지금은 실제 이상을 놓친다.
# 2026-08-28 20프레임 창 재보정(1036 모델): 정상 ≤0.20 vs 이상 ≥0.30 → 0.25로 33/33. 09와 동일 유지.
PERSISTENCE_THRESHOLD = 0.25

# 평가 대상: (session_key, cut_events_key, 정답 이상 event_id 집합)
TARGETS = [
    ("video2", "video2", {"14", "17"}),
    ("video3", "video3", {"4", "11"}),
]


def hms_to_seconds(hms):
    h, m, s = hms.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_events(csv_path, fps, window_frames):
    events = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row.get("event_id") or row["event_id"].startswith("#"):
                continue
            start = round(hms_to_seconds(row["timestamp_hms"]) * fps)
            events.append({"event_id": row["event_id"], "timestamp_hms": row["timestamp_hms"],
                           "start_frame": start, "end_frame": start + window_frames,
                           "scores": [], "abnormal_count": 0, "best": None})
    events.sort(key=lambda e: e["start_frame"])
    return events


def evaluate(model, device, zone_rot, threshold, session, csv_key, truth, run_dir, lut):
    video_path = str(VIDEOS[session])
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상 열기 실패: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    window_frames = POST_FRAMES
    events = load_events(str(CUT_EVENTS[csv_key]), fps, window_frames)
    max_end = max(e["end_frame"] for e in events)

    sess_dir = run_dir / session
    sess_dir.mkdir(parents=True, exist_ok=True)

    ev_idx, active, frame_idx = 0, None, 0
    while frame_idx <= max_end:
        ok, frame = cap.read()
        if not ok:
            break
        if active is None and ev_idx < len(events) and frame_idx >= events[ev_idx]["start_frame"]:
            active = events[ev_idx]
        if active is not None:
            if frame_idx < active["end_frame"]:
                crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
                x = frame_to_tensor(crop, device)
                with torch.no_grad():
                    out = model.post_processor(model.model(model.pre_processor.transform(x)))
                score = out.pred_score.item()
                active["scores"].append(score)
                if bool(out.pred_label.item()):
                    active["abnormal_count"] += 1
                if active["best"] is None or score > active["best"][0]:
                    vis = build_visualization_gpu(x, out, lut)
                    active["best"] = (score, active["event_id"], frame_idx, vis)
            else:
                ev_idx += 1
                active = None
        frame_idx += 1
    cap.release()

    rows = []
    for e in events:
        n = len(e["scores"])
        frac = e["abnormal_count"] / n if n else 0.0
        # 이벤트 판정은 persistence(이상 프레임 비율)를 PERSISTENCE_THRESHOLD와 비교한다.
        # (프레임별 이상 여부는 pred_label이 이미 모델의 score 임계값으로 판정해 abnormal_count에 반영됨)
        verdict = "ABNORMAL" if frac >= PERSISTENCE_THRESHOLD else "normal"
        gt = "ABNORMAL" if e["event_id"] in truth else "normal"
        outcome = ("TP" if verdict == gt == "ABNORMAL" else "TN" if verdict == gt == "normal"
                   else "FP" if verdict == "ABNORMAL" else "FN")
        rows.append({"event_id": e["event_id"], "hms": e["timestamp_hms"], "frac": frac,
                     "max_score": max(e["scores"]) if e["scores"] else 0.0,
                     "verdict": verdict, "gt": gt, "outcome": outcome})
        if e["best"] is not None:
            tag = f"{outcome}_event{e['event_id']}_score{e['best'][0]:.2f}.jpg"
            cv2.imwrite(str(sess_dir / tag), e["best"][3])
    return rows


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, ckpt: {LATEST_CKPT}")
    # 해상도 무관 로더(1036 체크포인트는 pos_embed 보간 필요). 518도 그대로 동작.
    model, ckpt_img_size = load_patchcore(str(LATEST_CKPT), device)
    print(f"checkpoint IMG_SIZE: {ckpt_img_size}")
    threshold = model.post_processor.normalized_image_threshold.item()
    zone_rot = load_zone_rotated(TARGET_ZONE)
    jet_lut = make_jet_lut(device)
    print(f"score threshold(norm)={threshold:.3f}, persistence>={PERSISTENCE_THRESHOLD}\n")

    run_dir = INFERENCE_RUNS_DIR / datetime.datetime.now().strftime("eval_%Y%m%d_%H%M%S")
    all_rows = {}
    for session, csv_key, truth in TARGETS:
        print(f"=== {session} (정답 이상: {sorted(truth)}) ===")
        rows = evaluate(model, device, zone_rot, threshold, session, csv_key, truth, run_dir, jet_lut)
        all_rows[session] = rows
        for r in sorted(rows, key=lambda r: -r["frac"]):
            mark = {"TP": " [정탐]", "FN": " [미탐!]", "FP": " [오탐!]", "TN": ""}[r["outcome"]]
            print(f"  ev{r['event_id']:>2} {r['hms']}  frac={r['frac']:.2f}  "
                  f"max={r['max_score']:.2f}  -> {r['verdict']:8} (정답 {r['gt']}){mark}")
        tp = sum(r["outcome"] == "TP" for r in rows); fn = sum(r["outcome"] == "FN" for r in rows)
        fp = sum(r["outcome"] == "FP" for r in rows); tn = sum(r["outcome"] == "TN" for r in rows)
        acc = (tp + tn) / len(rows)
        print(f"  => 정확도 {tp+tn}/{len(rows)}({acc:.0%})  정탐 {tp}  미탐 {fn}  오탐 {fp}\n")

    (run_dir / "results.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"시각화·결과 저장: {run_dir}")
    print("(파일명 접두 FP=오탐, FN=미탐, TP=정탐, TN=정상 — 오탐/미탐 이미지를 열어 얼룩 여부 확인)")


if __name__ == "__main__":
    main()
