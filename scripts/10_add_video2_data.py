"""mode_test_video_30fps.mp4(video2)에서 Zone C crop을 추출해 기존 frames_zoneC_stable에 합친다.
- 정상 16개 이벤트: 이벤트당 1fps로 5장씩 (총 80장)
- 이상 2개 이벤트(event14, event17): 5초 윈도우 전체(150장씩, 총 300장)
seek 손상을 피하기 위해 처음부터 순차 디코딩만 사용한다.
"""
import csv
import os

import cv2
from config import CUT_EVENTS, FRAMES_ZONEC_STABLE_DIR, VIDEOS
from zone_utils import load_zone_bbox

MODE = "video2"
VIDEO_PATH = str(VIDEOS[MODE])
CUT_EVENTS_CSV = CUT_EVENTS[MODE]
ABNORMAL_EVENT_IDS = {"14", "17"}
WINDOW_SEC = 5
NORMAL_SAMPLE_PER_SEC = 1  # 정상 이벤트: 초당 1프레임

OUT_ROOT = str(FRAMES_ZONEC_STABLE_DIR)


def hms_to_seconds(hms: str) -> float:
    h, m, s = hms.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def main():
    zone_c = load_zone_bbox("C_outlet")
    print(f"Zone C bbox_relative: {zone_c}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    window_frames = round(WINDOW_SEC * fps)
    normal_step = round(fps / NORMAL_SAMPLE_PER_SEC)
    print(f"video fps: {fps}, window_frames: {window_frames}, normal_step: {normal_step}")

    events = []
    with open(CUT_EVENTS_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sec = hms_to_seconds(row["timestamp_hms"])
            start_frame = round(sec * fps)
            events.append({
                "event_id": row["event_id"],
                "start_frame": start_frame,
                "end_frame": start_frame + window_frames,
                "is_abnormal": row["event_id"] in ABNORMAL_EVENT_IDS,
            })
    events.sort(key=lambda e: e["start_frame"])
    max_end_frame = max(e["end_frame"] for e in events)

    normal_dir = os.path.join(OUT_ROOT, "normal")
    abnormal_dir = os.path.join(OUT_ROOT, "abnormal")
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(abnormal_dir, exist_ok=True)

    event_idx = 0
    active = None
    frame_idx = 0
    saved_normal = 0
    saved_abnormal = 0

    while frame_idx <= max_end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        if active is None and event_idx < len(events) and frame_idx >= events[event_idx]["start_frame"]:
            active = events[event_idx]

        if active is not None:
            if frame_idx < active["end_frame"]:
                offset = frame_idx - active["start_frame"]
                should_save = active["is_abnormal"] or (offset % normal_step == 0)
                if should_save:
                    h, w = frame.shape[:2]
                    x0, y0, x1, y1 = zone_c
                    crop = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
                    label = "abnormal" if active["is_abnormal"] else "normal"
                    out_dir = abnormal_dir if active["is_abnormal"] else normal_dir
                    fname = f"vid2_event{active['event_id']}_frame{frame_idx:06d}.jpg"
                    cv2.imwrite(os.path.join(out_dir, fname), crop)
                    if label == "normal":
                        saved_normal += 1
                    else:
                        saved_abnormal += 1
            else:
                event_idx += 1
                active = None

        frame_idx += 1

    cap.release()
    print(f"saved normal: {saved_normal}, abnormal: {saved_abnormal}")
    print(f"normal_dir total now: {len(os.listdir(normal_dir))}")
    print(f"abnormal_dir total now: {len(os.listdir(abnormal_dir))}")


if __name__ == "__main__":
    main()
