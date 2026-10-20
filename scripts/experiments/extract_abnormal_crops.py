"""판별학습용 이상(방해) 크롭 추출 — 4개 D01 세션의 이상 이벤트(zone=BC_detect) 20프레임씩.

12는 SAVE_ABNORMAL=False라 이상 크롭을 안 남긴다. 판별 분류엔 이상 크롭이 필요하므로 여기서 뽑는다.
출력: dataset/zone_crops/BC_detect/abnormal/  (정상은 normal/에 이미 있음)
seek로 각 이벤트 위치로 점프(정지 크롭이라 미세 오차 무방).
"""
import importlib.util as il
import sys
from pathlib import Path

import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import LABELS_DIR, POST_FRAMES, PROJECT_ROOT, VIDEOS, zone_crop_dir
from zone_utils import crop_zone, load_zone_rotated

_spec = il.spec_from_file_location("m12", str(PROJECT_ROOT / "scripts/12_add_session_data.py"))
m12 = il.module_from_spec(_spec); _spec.loader.exec_module(m12)

TARGET_ZONE = "BC_detect"
SESSIONS = [
    ("d01", "cut_events_D01_20040101011856_auto.csv"),
    ("d01_0234", "cut_events_D01_20040101023424_auto.csv"),
    ("d01_0340", "cut_events_D01_20040101034044_auto.csv"),
    ("d01_0831", "cut_events_D01_20040101083101_auto.csv"),
]


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    out = zone_crop_dir(TARGET_ZONE) / "abnormal"
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for key, csv_name in SESSIONS:
        video = str(VIDEOS[key])
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        events = sorted([e for e in m12.load_events(str(LABELS_DIR / csv_name), fps, POST_FRAMES)
                         if e["kind"] == "abnormal"], key=lambda e: e["start_frame"])
        print(f"{key}: 이상 이벤트 {len(events)}개")
        fi = 0
        for e in events:
            while fi < e["start_frame"]:          # grab만으로 넘김(디코더 상태 유지 → 손상 없음)
                if not cap.grab():
                    break
                fi += 1
            for i in range(POST_FRAMES):
                ok, frame = cap.read()
                if not ok:
                    break
                crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
                fn = f"{key}_event{e['event_id']}_frame{fi:06d}.jpg"
                cv2.imwrite(str(out / fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                total += 1
                fi += 1
        cap.release()
    print(f"\n이상 크롭 총 {total}장 저장 -> {out}")


if __name__ == "__main__":
    main()
