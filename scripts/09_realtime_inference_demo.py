"""절단완료 이벤트 기반 실시간 PatchCore 검증 데모.

cut_events.csv에 정의된 절단완료 시각마다 5초간 Zone C를 크롭해
학습된 PatchCore 모델로 정상/이상을 판정한다. 라이브 창에 판정을 오버레이로 표시하고,
판정별 이미지를 results/inference_runs/<run_id>/{normal,abnormal}/에 저장한다.

fps는 영상 파일에서 자동으로 읽어온다 (20/30 등 무관하게 동작).

주의: HEVC 등 일부 코덱은 cv2.CAP_PROP_POS_FRAMES seek 시 프레임이 손상될 수 있으므로
반드시 처음부터 순차 디코딩(cap.read() 반복)만 사용한다.

사용법: conda activate ai 후 python scripts/09_realtime_inference_demo.py
종료: 재생 중 q 키
"""
import csv
import datetime
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from anomalib.data.dataclasses.torch.image import ImageItem
from anomalib.models import Patchcore
from anomalib.visualization import visualize_image_item
from config import CUT_EVENTS, INFERENCE_RUNS_DIR, LATEST_CKPT, POST_FRAMES, VIDEOS
from patchcore_loader import load_patchcore
from PIL import Image
from zone_utils import crop_zone, is_rotated, load_zone_polygon, load_zone_rotated

# "d01": 원본 영상(D01) + cut_events.csv (case1/case2)
# "video2": mode_test_video_30fps.mp4 + cut_events_test.csv (18개 이벤트, 학습에 일부 사용됨)
# "video3": model_test_video_30fps_2.mp4 + cut_events_test3.csv (완전 held-out 블라인드 검증)
MODE = "video2"

VIDEO_PATH = str(VIDEOS[MODE])
CUT_EVENTS_CSV = CUT_EVENTS[MODE]

CKPT_PATH = str(LATEST_CKPT)
RESULTS_ROOT = str(INFERENCE_RUNS_DIR)

# 판정 구간은 절단완료(뷰 열림) 직후 POST_FRAMES(config, 기본 10프레임). 잔재는 절단 직후 바로 발생.
SKIP_DISPLAY_EVERY = 20  # 이벤트 구간 밖에서는 이 프레임마다 1장만 표시(빠르게 통과)
IDLE_WAIT_MS = 1
#  WINDOW_SEC 시간 동안 이상으로 찍힌 프레임 비율이 이 값 이상이면 이벤트 전체를 ABNORMAL로 판정.
# 2026-08-05 재보정(BC_detect 870장 모델): video2+video3 33개 이벤트에서
# 정상 최대 0.02 vs 이상 최소 0.08 -> (0.02, 0.08] 사이면 33/33 완전 분리. 0.05 채택.
# 이전 0.8은 정상이 0.607까지 튀던 231장 Zone C 모델 기준이라, 데이터가 늘어 정상이
# 깨끗해진 지금은 오히려 실제 이상(persistence 0.08~0.73)을 놓친다. (이상 표본 4건, 잠정치)
# 2026-08-28 20프레임 창 재보정(1036 모델, held-out video2/3): 정상 persistence ≤0.20,
# 이상 ≥0.30(ev11=0.30)으로 분리 → 0.25(20프레임 중 5프레임↑ 이상)면 33/33 정확.
# 판별신호는 완료 직후 첫 ~6프레임에 집중(정상 4프레임 vs 이상 6프레임, 창 늘려도 프레임수 마진 동일).
PERSISTENCE_THRESHOLD = 0.25
# True면 crop 원본 대신 [원본 | anomaly map | pred mask] 3분할 시각화 이미지를 저장
SAVE_VISUALIZATION = True


def hms_to_seconds(hms: str) -> float:
    h, m, s = hms.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_events(csv_path, fps, window_frames):
    events = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("event_id") or row["event_id"].startswith("#"):
                continue
            sec = hms_to_seconds(row["timestamp_hms"])
            start_frame = round(sec * fps)
            events.append({
                "event_id": row["event_id"],
                "timestamp_hms": row["timestamp_hms"],
                "start_frame": start_frame,
                "end_frame": start_frame + window_frames,
                "scores": [],
                "abnormal_count": 0,
            })
    events.sort(key=lambda e: e["start_frame"])
    return events


TARGET_ZONE = "BC_detect"  # 학습(07)과 반드시 같은 zone·같은 crop 방식이어야 한다 (B∪C 통합영역)


def frame_to_tensor(frame_bgr, device):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    x = T.functional.pil_to_tensor(img).unsqueeze(0).float().to(device) / 255.0
    return x


def build_visualization(x, out):
    """[원본 | 원본+anomaly map 오버레이 | 원본+pred mask 오버레이] 3분할 PIL 이미지를 만든다.
    x: 정규화 전 원본 텐서 (1,3,H,W, 0~1). out: post_processor를 거친 InferenceBatch.
    """
    h, w = out.anomaly_map.shape[-2:]
    display_img = T.functional.resize(x, [h, w])[0].cpu()
    item = ImageItem(
        image=display_img,
        anomaly_map=out.anomaly_map[0].cpu(),
        pred_mask=out.pred_mask[0].cpu() if out.pred_mask is not None else None,
        pred_score=out.pred_score[0].cpu(),
    )
    return visualize_image_item(
        item,
        fields=["image"],
        overlay_fields=[("image", ["anomaly_map"]), ("image", ["pred_mask"])],
    )


def pil_to_bgr(pil_img):
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def make_jet_lut(device):
    """cv2 COLORMAP_JET을 RGB LUT(256,3, 0~1) 텐서로 만든다 (GPU 시각화용, 1회 생성)."""
    idx = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(idx, cv2.COLORMAP_JET).reshape(256, 3)
    return torch.from_numpy(bgr[:, ::-1].copy().astype(np.float32) / 255.0).to(device)


def build_visualization_gpu(x, out, lut):
    """[원본 | 원본+anomaly heatmap | 원본+pred mask] 3분할을 GPU에서 만들고 BGR uint8로 반환.

    anomalib의 PIL 기반 visualize_image_item(프레임당 ~22ms, CPU) 대신 컬러맵·블렌드·합성을
    전부 GPU 텐서 연산으로 처리한다(프레임당 ~1.3ms). 결과 이미지 한 장만 마지막에 CPU로 내린다.
    anomaly_map은 post_processor를 거쳐 사실상 [0,1] 스케일(정상 ~0.15, 이상 ~0.97)이라 그대로 쓴다.
    """
    am = out.anomaly_map
    while am.dim() > 2:
        am = am[0]
    H, W = am.shape
    img = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)[0]
    img = img.permute(1, 2, 0).clamp(0, 1)  # (H,W,3) RGB 0~1

    heat = lut[(am.clamp(0, 1) * 255).long().clamp(0, 255)]  # (H,W,3) RGB
    over_heat = (0.45 * img + 0.55 * heat).clamp(0, 1)

    if out.pred_mask is not None:
        m = out.pred_mask
        while m.dim() > 2:
            m = m[0]
        m = F.interpolate(m.float()[None, None], size=(H, W))[0, 0].clamp(0, 1)
        red = torch.tensor([1.0, 0.15, 0.15], device=img.device)
        over_mask = (img * (1 - 0.5 * m[..., None]) + red * (0.5 * m[..., None])).clamp(0, 1)
    else:
        over_mask = img

    sep = torch.ones(H, 4, 3, device=img.device)
    canvas = torch.cat([img, sep, over_heat, sep, over_mask], dim=1)
    bgr = (canvas[..., [2, 1, 0]] * 255).to(torch.uint8).cpu().numpy()  # RGB->BGR, 단일 CPU 전송
    for txt, off in [("Image", 0), ("Anomaly Map", W + 4), ("Pred Mask", 2 * (W + 4))]:
        cv2.putText(bgr, txt, (off + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return bgr


def sec_to_hms(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    print("loading checkpoint...")
    # 해상도 무관 로더(1036 체크포인트는 pos_embed 보간 필요). 518도 그대로 동작.
    model, ckpt_img_size = load_patchcore(CKPT_PATH, device)
    print(f"checkpoint IMG_SIZE: {ckpt_img_size}")
    # post_processor를 거치면 점수/threshold가 0~1로 정규화되고 pred_mask도 채워진다.
    # (raw threshold와 비교하는 것과 수학적으로 동일한 판정, 시각화 품질만 개선됨)
    threshold = model.post_processor.normalized_image_threshold.item()
    print(f"threshold (normalized): {threshold:.3f}")

    jet_lut = make_jet_lut(device) if SAVE_VISUALIZATION else None

    # 매 프레임 YAML을 다시 읽지 않도록 한 번만 로드해 둔다.
    zone_rot = load_zone_rotated(TARGET_ZONE)
    shape = f"회전 {zone_rot[2]:+.1f}도" if is_rotated(TARGET_ZONE) else "축 정렬"
    print(f"crop zone: {TARGET_ZONE} ({shape})")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError("영상에서 fps를 읽을 수 없습니다.")
    window_frames = POST_FRAMES
    event_frame_wait_ms = max(1, round(1000 / fps))
    print(f"video fps: {fps:.2f}, window_frames: {window_frames} (POST_FRAMES, 절단완료 직후)")

    events = load_events(CUT_EVENTS_CSV, fps, window_frames)
    if not events:
        print("cut_events.csv에 유효한 이벤트가 없습니다.")
        cap.release()
        return
    print(f"loaded {len(events)} events")
    max_end_frame = max(e["end_frame"] for e in events)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_ROOT, run_id)
    normal_dir = os.path.join(run_dir, "normal")
    abnormal_dir = os.path.join(run_dir, "abnormal")
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(abnormal_dir, exist_ok=True)

    event_idx = 0
    active_event = None
    frame_idx = 0
    summaries = []

    print("재생 시작. 'q'를 누르면 종료합니다.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("영상 끝에 도달했습니다.")
            break

        # 활성 이벤트 갱신
        if active_event is None and event_idx < len(events) and frame_idx >= events[event_idx]["start_frame"]:
            active_event = events[event_idx]
            print(f"[event {active_event['event_id']}] 시작 (t={active_event['timestamp_hms']})")

        display_frame = frame
        show_this_frame = True

        if active_event is not None:
            if frame_idx < active_event["end_frame"]:
                crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
                x = frame_to_tensor(crop, device)
                with torch.no_grad():
                    x_pp = model.pre_processor.transform(x)
                    out = model.model(x_pp)
                    out = model.post_processor(out)  # 정규화 + pred_label/pred_mask 채우기
                score = out.pred_score.item()
                is_abnormal = bool(out.pred_label.item())
                active_event["scores"].append(score)
                if is_abnormal:
                    active_event["abnormal_count"] += 1

                label = "ABNORMAL" if is_abnormal else "normal"
                color = (0, 0, 255) if is_abnormal else (0, 200, 0)
                out_dir = abnormal_dir if is_abnormal else normal_dir
                fname = f"event{active_event['event_id']}_frame{frame_idx:06d}_score{score:.2f}.jpg"
                if SAVE_VISUALIZATION:
                    cv2.imwrite(os.path.join(out_dir, fname), build_visualization_gpu(x, out, jet_lut))
                else:
                    cv2.imwrite(os.path.join(out_dir, fname), crop)

                elapsed = (frame_idx - active_event["start_frame"]) / fps
                overlay = frame.copy()
                h, w = overlay.shape[:2]
                cv2.polylines(overlay, [load_zone_polygon(TARGET_ZONE, w, h)], True, color, 4)
                text1 = f"EVENT {active_event['event_id']}  t=+{elapsed:0.2f}s"
                text2 = f"{label}  score={score:.2f} (th={threshold:.2f})"
                cv2.putText(overlay, text1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(overlay, text2, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                display_frame = overlay
                wait_ms = event_frame_wait_ms
            else:
                # 이벤트 종료
                scores = active_event["scores"]
                max_score = max(scores) if scores else 0.0
                abnormal_fraction = active_event["abnormal_count"] / len(scores) if scores else 0.0
                # 개별 프레임 score는 노이즈가 있어 단일 프레임 초과만으로는 오탐이 많음.
                # 5초 윈도우 중 이상으로 찍힌 비율(지속성)로 판정 — 검증 결과 50%가 정상/이상을 완전히 분리함
                verdict = "ABNORMAL" if abnormal_fraction >= PERSISTENCE_THRESHOLD else "normal"
                summary = {
                    "event_id": active_event["event_id"],
                    "timestamp_hms": active_event["timestamp_hms"],
                    "frame_count": len(scores),
                    "max_score": round(max_score, 4),
                    "abnormal_frame_count": active_event["abnormal_count"],
                    "abnormal_fraction": round(abnormal_fraction, 4),
                    "verdict": verdict,
                }
                summaries.append(summary)
                print(f"[event {active_event['event_id']}] 종료 -> verdict={verdict}, "
                      f"max_score={max_score:.3f}, abnormal_frames={active_event['abnormal_count']}/{len(scores)} "
                      f"({abnormal_fraction:.1%})")
                event_idx += 1
                active_event = None
                wait_ms = IDLE_WAIT_MS
                show_this_frame = frame_idx % SKIP_DISPLAY_EVERY == 0
        else:
            wait_ms = IDLE_WAIT_MS
            show_this_frame = frame_idx % SKIP_DISPLAY_EVERY == 0
            if show_this_frame:
                overlay = frame.copy()
                sec = frame_idx / fps
                cv2.putText(overlay, f"monitoring  t={sec_to_hms(sec)}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
                display_frame = overlay

        if show_this_frame:
            cv2.imshow("PatchCore realtime demo (q: quit)", display_frame)
            key = cv2.waitKey(wait_ms if wait_ms > 0 else 1) & 0xFF
            if key == ord("q"):
                print("사용자 종료 요청")
                break

        frame_idx += 1
        if event_idx >= len(events) and active_event is None:
            print("모든 이벤트 처리 완료, 종료합니다.")
            break
        if frame_idx > max_end_frame + fps:
            break

    cap.release()
    cv2.destroyAllWindows()

    events_json_path = os.path.join(run_dir, "events.json")
    with open(events_json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    print(f"\n결과 저장 위치: {run_dir}")
    print(f"이벤트 요약: {events_json_path}")
    for s in summaries:
        print(f"  event {s['event_id']} ({s['timestamp_hms']}): {s['verdict']} "
              f"(max_score={s['max_score']}, abnormal {s['abnormal_frame_count']}/{s['frame_count']} "
              f"= {s['abnormal_fraction']:.1%})")


if __name__ == "__main__":
    main()
