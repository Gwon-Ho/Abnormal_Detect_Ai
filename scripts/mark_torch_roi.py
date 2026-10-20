"""절단완료 판정용 '토치 홈' 템플릿 지정 도구.

완료 프레임(토치가 홈 위치에 온 순간)을 띄우고, 마우스로 토치 영역을 박스로 드래그해
템플릿으로 저장한다. auto_label.py가 이 템플릿과 매 프레임을 픽셀 비교(matchTemplate)해
토치 홈 도착=절단완료를 판정한다. 판재는 형상마다 다르니 '토치'만 포함되게 박스를 잡을 것.

사용법:
    python scripts/mark_torch_roi.py [영상경로 또는 session_key] [완료시각 HH:MM:SS]
      인자 없으면 D01_0602의 01:03:55(검증된 완료 프레임)를 사용.

조작: 마우스로 드래그해 박스 → ENTER/SPACE 확정, c=취소.
"""
import json
import sys

import cv2
from config import (TORCH_TEMPLATE, TORCH_TEMPLATE_META, VIDEOS)

DISPLAY_MAX_W = 1400


def hms_to_sec(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


def get_frame(video_path, sec):
    """순차 디코딩으로 목표 프레임 확보(HEVC seek 손상 회피). 1회용이라 조금 느려도 안전."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    target = int(sec * fps)
    print(f"  프레임 {target}까지 디코딩 중... (잠시)")
    fi, frame = 0, None
    while fi <= target:
        ok, f = cap.read()
        if not ok:
            break
        frame = f
        fi += 1
    cap.release()
    if frame is None:
        raise RuntimeError("프레임을 읽지 못했습니다.")
    return frame, fps


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "d01_0602"
    thms = sys.argv[2] if len(sys.argv) > 2 else "01:03:55"
    video_path = str(VIDEOS[target]) if target in VIDEOS else target
    sec = hms_to_sec(thms)
    print(f"영상: {video_path}\n완료 프레임 시각: {thms} ({sec}s)")

    frame, fps = get_frame(video_path, sec)
    H, W = frame.shape[:2]
    scale = min(1.0, DISPLAY_MAX_W / W)
    disp = cv2.resize(frame, (int(W * scale), int(H * scale)))

    print("\n토치(홈 위치) 영역을 마우스로 드래그하세요. ENTER/SPACE=확정, c=취소")
    print("판재는 형상마다 다르니 '토치'만 들어가게 잡으세요.")
    r = cv2.selectROI("토치 홈 영역 지정", disp, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        print("취소됨(박스 없음)."); return

    # 표시 좌표 → 원본 좌표
    x, y, w, h = [int(round(v / scale)) for v in r]
    template = frame[y:y + h, x:x + w]
    cv2.imwrite(str(TORCH_TEMPLATE), template)
    meta = {"roi": [x, y, w, h], "source": f"{video_path}@{thms}",
            "frame_w": W, "frame_h": H}
    TORCH_TEMPLATE_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장 완료:")
    print(f"  템플릿: {TORCH_TEMPLATE}  (크기 {w}x{h})")
    print(f"  메타  : {TORCH_TEMPLATE_META}  (roi=[{x},{y},{w},{h}], 원본 {W}x{H})")
    print("이제 python scripts/auto_label.py <영상> 을 돌리면 이 템플릿으로 완료를 판정합니다.")


if __name__ == "__main__":
    main()
