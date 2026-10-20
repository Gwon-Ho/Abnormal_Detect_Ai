"""case1/case2 구간(앞뒤 10초 패딩)만 잘라 짧은 테스트용 mp4를 만든다.
09_realtime_inference_demo.py를 빠르게 반복 테스트하기 위한 1회성 유틸.
seek이 손상되므로 처음부터 순차 디코딩하며 필요한 프레임만 기록한다.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import VIDEO_DIR, VIDEOS

SRC_VIDEO = str(VIDEOS["d01"])
OUT_VIDEO = str(VIDEO_DIR / "test_clip.mp4")
FPS = 20
PAD_SEC = 10

# (원본 기준 절단완료 시각의 frame_idx, 5초 이벤트 윈도우 시작점)
EVENT_START_FRAMES = [78640, 88320]  # case1, case2


def main():
    segments = []
    for start in EVENT_START_FRAMES:
        seg_start = max(0, start - PAD_SEC * FPS)
        seg_end = start + 5 * FPS + PAD_SEC * FPS  # 5초 이벤트 + 뒤쪽 패딩
        segments.append((seg_start, seg_end))
    print("segments (원본 frame_idx 기준):", segments)

    cap = cv2.VideoCapture(SRC_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {SRC_VIDEO}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_VIDEO, fourcc, FPS, (w, h))

    max_frame = max(seg[1] for seg in segments)
    frame_idx = 0
    written = 0
    clip_event_starts = []

    while frame_idx <= max_frame:
        ok, frame = cap.read()
        if not ok:
            break

        for seg_start, seg_end in segments:
            if seg_start <= frame_idx < seg_end:
                if frame_idx in EVENT_START_FRAMES:
                    clip_event_starts.append(written)
                writer.write(frame)
                written += 1
                break

        frame_idx += 1
        if frame_idx % 9000 == 0:
            print(f"  progress: {frame_idx}/{max_frame}")

    cap.release()
    writer.release()

    print(f"\nsaved: {OUT_VIDEO} ({written} frames, {written / FPS:.1f}s)")
    print("clip 내 이벤트 시작 frame_idx:", clip_event_starts)
    for i, f in enumerate(clip_event_starts, start=1):
        sec = f / FPS
        h_ = int(sec // 3600)
        m_ = int((sec % 3600) // 60)
        s_ = sec % 60
        print(f"  event {i}: frame {f} -> {h_:02d}:{m_:02d}:{s_:05.2f}")


if __name__ == "__main__":
    main()
