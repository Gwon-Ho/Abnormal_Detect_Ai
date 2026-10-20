"""임의의 세션 영상 + cut_events CSV에서 Zone C crop을 추출해 frames_zoneC_stable에 '추가'한다.

10_add_video2_data.py를 세션 무관하게 일반화한 것. 두 가지가 다르다.
  - 이상 이벤트를 코드에 하드코딩하지 않고 CSV의 is_abnormal 컬럼에서 읽는다
    (11_mark_cut_events.py가 이 컬럼을 채워준다).
  - 기존 데이터를 지우지 않고 추가만 한다. 06과 달리 rmtree를 하지 않으므로
    다른 세션 데이터가 날아가지 않는다.

- 정상 이벤트: 이벤트당 1fps로 샘플링 (5초 -> 5장)
- 이상 이벤트: 5초 윈도우 전체 프레임

이 스크립트는 통합영역 BC_detect(B∪C) crop을 만들며, **B 또는 C 이상을 abnormal로 취급**한다.
통합영역 밖(A_inlet)에서만 발생한 이상은 OTHER_ZONE_POLICY에 따라 처리한다.

seek 손상을 피하기 위해 처음부터 순차 디코딩만 사용한다.

사용법:
    conda activate ai
    python scripts/12_add_session_data.py <session_key> [cut_events CSV 경로]

    예) python scripts/12_add_session_data.py d01_2
"""
import csv
import os
import sys

import cv2
from config import CUT_EVENTS, POST_FRAMES, VIDEOS, zone_crop_dir
from zone_utils import crop_zone, is_rotated, load_zone_rotated

# 절단완료 직후 POST_FRAMES(config 공통, 09/15와 동일). 창이 짧으므로 정상은 매 프레임 조밀 추출.
# (기존 5초·1fps=이벤트당 ~5장 → 10프레임 전량=이벤트당 10장, 절단 직후에 집중)

# PatchCore는 정상만으로 학습하고, 평가(persistence)는 09가 영상에서 직접 한다.
# 따라서 이상 crop을 폴더에 저장할 필요가 없다(어디서도 소비되지 않음).
# False면 이상 이벤트는 프레임을 저장하지 않고 개수만 집계한다.
SAVE_ABNORMAL = False

TARGET_ZONE = "BC_detect"   # 절단·배출 통합 탐지영역 (B∪C)

# 이 통합영역(B∪C)에 속하는 zone. 이 중 하나라도 이상이면 abnormal로 본다.
# 2-zone 체계에서 라벨은 BC_detect로 찍히고, 옛 CSV의 B_cut_center/C_outlet도 함께 인정한다.
TARGET_MEMBERS = {"BC_detect", "B_cut_center", "C_outlet"}

# 통합영역 밖(A_inlet)에서만 이상이 발생한 이벤트를 어떻게 볼 것인가.
#   "skip"   : 학습셋에서 제외 (기본값). A 이상이 B∪C 외관에 영향을 줬는지 단정할 수 없으므로
#              정상 memory bank를 오염시키지 않는 쪽을 택한다.
#   "normal" : 정상으로 편입. B∪C 자체는 정상이라는 판단이 확실할 때 데이터를 더 얻는 선택.
OTHER_ZONE_POLICY = "skip"


def hms_to_seconds(hms: str) -> float:
    h, m, s = hms.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def resolve_args():
    if len(sys.argv) < 2:
        print(__doc__)
        print(f"등록된 session_key: {', '.join(VIDEOS)}")
        sys.exit(1)

    session = sys.argv[1]
    if session not in VIDEOS:
        print(f"'{session}'는 config.py의 VIDEOS에 없습니다. 먼저 등록해 주세요.")
        print(f"등록된 session_key: {', '.join(VIDEOS)}")
        sys.exit(1)

    if len(sys.argv) > 2:
        csv_path = os.path.abspath(sys.argv[2])
    elif session in CUT_EVENTS:
        csv_path = str(CUT_EVENTS[session])
    else:
        print(f"'{session}'의 cut_events CSV가 config.py에 없습니다. 경로를 인자로 주세요.")
        sys.exit(1)

    if not os.path.exists(csv_path):
        print(f"cut_events CSV가 없습니다: {csv_path}")
        print("11_mark_cut_events.py로 먼저 만들어 주세요.")
        sys.exit(1)

    return session, str(VIDEOS[session]), csv_path


def load_events(csv_path, fps, window_frames):
    """CSV를 읽어 이벤트별 처리 방식을 정한다.

    kind: "abnormal"(B∪C 이상) / "normal"(이상 없음) / "skip"(통합영역 밖 이상) / "unknown"(zone 미기재)
    """
    events = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row.get("event_id") or row["event_id"].startswith("#"):
                continue
            zones = {z.strip() for z in (row.get("zone") or "").split(",") if z.strip()}
            flagged = str(row.get("is_abnormal", "")).strip().lower() in ("1", "true", "y", "yes")

            if zones & TARGET_MEMBERS:   # 통합영역 안(B 또는 C)에서 이상
                kind = "abnormal"
            elif zones:                  # 통합영역 밖(A)에서만 발생한 이상
                kind = OTHER_ZONE_POLICY
            elif flagged:                # zone 없이 이상으로만 기록된 옛 CSV -> 판단 불가
                kind = "unknown"
            else:
                kind = "normal"

            # frame_idx(정수)를 우선 사용 — Excel이 timestamp_hms의 '시(hour)'를 날려버리는
            # 문제를 회피(정수 컬럼은 Excel이 변형하지 않음). 없으면 timestamp_hms로 폴백.
            if str(row.get("frame_idx") or "").strip():
                start_frame = int(row["frame_idx"])
            else:
                start_frame = round(hms_to_seconds(row["timestamp_hms"]) * fps)
            events.append({
                "event_id": row["event_id"],
                "start_frame": start_frame,
                "end_frame": start_frame + window_frames,
                "kind": kind,
                "zones": zones,
            })
    events.sort(key=lambda e: e["start_frame"])
    return events


def main():
    session, video_path, csv_path = resolve_args()
    print(f"session : {session}")
    print(f"영상    : {video_path}")
    print(f"이벤트  : {csv_path}")

    zone_rot = load_zone_rotated(TARGET_ZONE)
    shape = f"회전 {zone_rot[2]:+.1f}도" if is_rotated(TARGET_ZONE) else "축 정렬"
    print(f"crop zone : {TARGET_ZONE} ({shape})")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError("영상에서 fps를 읽을 수 없습니다.")
    window_frames = POST_FRAMES
    normal_step = 1  # 짧은 창이라 매 프레임 추출
    print(f"fps={fps:.2f}, window_frames={window_frames}(POST_FRAMES), normal_step={normal_step}")

    events = load_events(csv_path, fps, window_frames)
    if not events:
        print("CSV에 유효한 이벤트가 없습니다.")
        cap.release()
        return
    counts = {k: sum(1 for e in events if e["kind"] == k) for k in ("abnormal", "normal", "skip", "unknown")}
    print(f"이벤트 {len(events)}개 -> B∪C 이상 {counts['abnormal']}, 정상 {counts['normal']}, "
          f"통합영역 밖 이상 {counts['skip']}, zone 미기재 이상 {counts['unknown']}")
    for e in events:
        if e["kind"] == "skip":
            print(f"  제외: event {e['event_id']} — {','.join(sorted(e['zones']))} 이상 "
                  f"(OTHER_ZONE_POLICY='skip')")
        elif e["kind"] == "unknown":
            print(f"  제외: event {e['event_id']} — 이상이지만 zone이 없어 판단 불가. "
                  f"11_mark_cut_events.py로 zone을 지정해 주세요.")
    if counts["abnormal"] == 0:
        print(f"  주의: {TARGET_ZONE} 이상 이벤트가 0개입니다. CSV의 zone 컬럼을 확인하세요.")

    out_root = zone_crop_dir(TARGET_ZONE)
    normal_dir = out_root / "normal"
    abnormal_dir = out_root / "abnormal"
    normal_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_ABNORMAL:
        abnormal_dir.mkdir(parents=True, exist_ok=True)
    print(f"출력    : {out_root}  (이상 저장: {'예' if SAVE_ABNORMAL else '아니오 — 정상만'})")

    dirs = (normal_dir, abnormal_dir) if SAVE_ABNORMAL else (normal_dir,)
    before = {"normal": len(list(normal_dir.iterdir())),
              "abnormal": len(list(abnormal_dir.iterdir())) if abnormal_dir.exists() else 0}
    existing = [p.name for d in dirs for p in d.iterdir() if p.name.startswith(f"{session}_")]
    if existing:
        print(f"  주의: '{session}_' 접두사 파일이 이미 {len(existing)}장 있습니다. 같은 이름은 덮어씁니다.")

    max_end_frame = max(e["end_frame"] for e in events)
    event_idx = 0
    active = None
    frame_idx = 0
    saved = {"normal": 0, "abnormal": 0}

    while frame_idx <= max_end_frame:
        ok, frame = cap.read()
        if not ok:
            print(f"영상이 frame {frame_idx}에서 끝났습니다 (마지막 이벤트 종료는 {max_end_frame}).")
            break

        if active is None and event_idx < len(events) and frame_idx >= events[event_idx]["start_frame"]:
            active = events[event_idx]

        if active is not None:
            if frame_idx < active["end_frame"]:
                kind = active["kind"]
                offset = frame_idx - active["start_frame"]
                # 정상: 1fps 샘플. 이상: SAVE_ABNORMAL일 때만 윈도우 전체. skip/unknown은 저장 안 함.
                take = ((kind == "abnormal" and SAVE_ABNORMAL)
                        or (kind == "normal" and offset % normal_step == 0))
                if take:
                    crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
                    out_dir = abnormal_dir if kind == "abnormal" else normal_dir
                    fname = f"{session}_event{active['event_id']}_frame{frame_idx:06d}.jpg"
                    cv2.imwrite(str(out_dir / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved[kind] += 1
            else:
                event_idx += 1
                active = None

        frame_idx += 1

    cap.release()

    after = {"normal": len(list(normal_dir.iterdir())),
             "abnormal": len(list(abnormal_dir.iterdir())) if abnormal_dir.exists() else 0}
    print(f"\n이번에 저장: 정상 {saved['normal']}장, 이상 {saved['abnormal']}장"
          f"{'' if SAVE_ABNORMAL else ' (이상은 저장 안 함, 개수만 집계)'}")
    print(f"{out_root.name} 합계: 정상 {before['normal']} -> {after['normal']}")


if __name__ == "__main__":
    main()
