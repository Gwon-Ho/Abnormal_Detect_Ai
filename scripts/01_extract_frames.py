"""D01 영상에서 정상(1fps 샘플링) / 이상(20fps 전체) 프레임을 추출하고 metadata CSV를 만든다.

주의: cv2.CAP_PROP_POS_FRAMES seek은 이 HEVC 영상에서 프레임 손상을 유발함
(B-frame 참조 프레임 유실, "Could not find ref with POC" 경고 확인됨).
따라서 seek 없이 순차 디코딩(cap.read() 반복)만 사용한다.
"""
import csv
import os
import time

import cv2
from config import DATASET_ROOT, FRAMES_CSV, VIDEOS

VIDEO_PATH = str(VIDEOS["d01"])
OUT_ROOT = str(DATASET_ROOT)
FPS = 20
NORMAL_SAMPLE_INTERVAL_SEC = 1
BUFFER_SEC = 5  # 이상 구간 앞뒤 버퍼 -> 정상 세트에서 제외 (전이 구간 오염 방지)

ABNORMAL_SEGMENTS = [
    {"case_id": "case1", "start_sec": 1 * 3600 + 5 * 60 + 32, "end_sec": 1 * 3600 + 5 * 60 + 49},
    {"case_id": "case2", "start_sec": 1 * 3600 + 13 * 60 + 36, "end_sec": 1 * 3600 + 13 * 60 + 46},
]


def sec_to_hms(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def build_ranges():
    normal_step = int(FPS * NORMAL_SAMPLE_INTERVAL_SEC)
    abnormal_ranges = []
    exclusion_ranges = []
    for seg in ABNORMAL_SEGMENTS:
        start_f = int(seg["start_sec"] * FPS)
        end_f = int(seg["end_sec"] * FPS)
        abnormal_ranges.append((seg["case_id"], start_f, end_f))
        exclusion_ranges.append((start_f - BUFFER_SEC * FPS, end_f + BUFFER_SEC * FPS))
    return normal_step, abnormal_ranges, exclusion_ranges


def which_abnormal_case(frame_idx, abnormal_ranges):
    for case_id, start_f, end_f in abnormal_ranges:
        if start_f <= frame_idx <= end_f:
            return case_id
    return None


def is_excluded(frame_idx, exclusion_ranges):
    return any(start <= frame_idx <= end for start, end in exclusion_ranges)


def main():
    normal_step, abnormal_ranges, exclusion_ranges = build_ranges()

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {VIDEO_PATH}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"total_frames={total_frames}, fps={FPS}", flush=True)

    rows = []
    normal_count = 0
    abnormal_count = 0
    frame_idx = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        case_id = which_abnormal_case(frame_idx, abnormal_ranges)
        sec = frame_idx / FPS

        if case_id is not None:
            fname = f"{case_id}_{frame_idx:06d}.jpg"
            fpath = os.path.join(OUT_ROOT, "frames", "abnormal", case_id, fname)
            cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(sec, 2),
                "timestamp_hms": sec_to_hms(sec),
                "label": "abnormal",
                "case_id": case_id,
                "file_path": os.path.relpath(fpath, OUT_ROOT),
            })
            abnormal_count += 1
        elif frame_idx % normal_step == 0 and not is_excluded(frame_idx, exclusion_ranges):
            fname = f"normal_{frame_idx:06d}.jpg"
            fpath = os.path.join(OUT_ROOT, "frames", "normal", fname)
            cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(sec, 2),
                "timestamp_hms": sec_to_hms(sec),
                "label": "normal",
                "case_id": "",
                "file_path": os.path.relpath(fpath, OUT_ROOT),
            })
            normal_count += 1

        frame_idx += 1
        if frame_idx % 9000 == 0:
            elapsed = time.time() - t0
            pct = frame_idx / total_frames * 100
            print(f"  progress {frame_idx}/{total_frames} ({pct:.1f}%) "
                  f"normal={normal_count} abnormal={abnormal_count} elapsed={elapsed/60:.1f}min",
                  flush=True)

    cap.release()

    csv_path = FRAMES_CSV
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_idx", "timestamp_sec", "timestamp_hms", "label", "case_id", "file_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\ndone. normal={normal_count} abnormal={abnormal_count} total_rows={len(rows)}", flush=True)
    print(f"metadata saved: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
