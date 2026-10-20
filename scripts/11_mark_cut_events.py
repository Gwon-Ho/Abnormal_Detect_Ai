"""영상을 재생하며 절단완료 시점을 키보드로 찍어 cut_events CSV를 만드는 라벨링 도구.

지금까지는 영상을 눈으로 훑으며 시각을 손으로 받아적었는데, 그 과정을 대체한다.
출력 CSV는 기존 cut_events_*.csv와 호환된다(event_id, timestamp_hms) + is_abnormal, zone 컬럼 추가.

이상 라벨에는 반드시 zone을 함께 붙인다. zone별로 모델을 따로 두는 구조라, zone을 적지 않은
이상 라벨은 평가를 오염시킨다. 실제로 video3 event4를 zone 없이 "이상"으로만 기록해 두었다가,
Zone C 모델이 그것을 정상이라 판정한 것을 "미탐"으로 잘못 집계한 적이 있다
(실제로는 Zone B에서 발생한 이상이라 Zone C 관점에서는 정답이 정상이었다).
그래서 이 도구는 이상 표시 키가 곧 zone 지정 키다 — zone 없는 이상은 만들 수 없다.

주의: HEVC 영상은 cv2 seek 시 프레임이 손상되므로 seek을 일절 쓰지 않는다.
      빨리감기는 grab()으로 디코딩만 건너뛰고, 되감기는 최근 프레임 버퍼로 처리한다.
      따라서 버퍼 길이(BACK_BUFFER)를 넘는 되감기는 불가능하다.

사용법:
    conda activate ai
    python scripts/11_mark_cut_events.py <session_key 또는 영상경로> [출력CSV경로]

    예) python scripts/11_mark_cut_events.py d01_0234
        python scripts/11_mark_cut_events.py "D:\\새영상.mp4" C:\\ai_dev_ws\\labels\\cut_events_test4.csv

CPU 부하를 줄이려면 14_make_proxy.py로 저해상도 프록시를 먼저 만들어 둔다.
프록시가 있으면 이 도구가 자동으로 프록시를 배경으로 쓴다(원본과 프레임 수·시각 동일).

마킹은 할 때마다 CSV에 자동 저장된다(크래시로 유실 방지).

키 조작:
    space   재생 / 일시정지
    m       현재 프레임을 절단완료 시점으로 마킹 (기본값 = 정상)
    b / c   마지막 마킹을 '이상(절단+배출)'으로 토글 (둘 다 같은 BC_detect)
    a       마지막 마킹을 '이상(유입측 A)'으로 토글 (희귀)
    n       마지막 마킹을 정상으로 되돌림
    u       마지막 마킹 취소
    ] [     배속 올리기 / 내리기 (1x ~ 64x)
    . ,     1프레임 앞 / 뒤 (일시정지)
    s       수동 저장 (자동저장되므로 보통 불필요)
    q, ESC  종료 (마킹은 이미 자동저장돼 있음)

잘못 찍었으면 u(취소)를 쓰면 되고, 취소도 즉시 파일에 반영된다.
"""
import csv
import os
import sys
from collections import deque

import cv2
import numpy as np
from config import CUT_EVENTS, LABELS_DIR, VIDEOS, video_proxy
from zone_utils import load_zone_polygon, load_zone_rotated

DISPLAY_MAX_WIDTH = 1280   # 원본/프록시를 화면에 맞게 축소
BACK_BUFFER = 120          # 되감기용 최근 프레임 보관 수 (표시 크기 기준)
SPEEDS = [1, 2, 4, 8, 16, 32, 64]
DEFAULT_SPEED_IDX = 2      # 4배속으로 시작

# 2-zone 체계(2026-08-03 결정): A(자재 투입) / B(절단+배출).
# 영상에서 배출측(C) 문제도 실제로는 절단부(B) 위치에서 일어나 B/C 구분이 불명확하다.
# 탐지영역을 이미 B∪C(=BC_detect)로 합쳤으므로 라벨도 절단+배출을 하나로 본다.
# 화면 표시·라벨 대상 영역:
DISPLAY_ZONES = [
    ("A_inlet", "A", (0, 165, 255)),     # 유입측 (주황) — 관측된 이상 없음, 분리 유지
    ("BC_detect", "B", (0, 220, 220)),   # 절단+배출 (노랑) — 탐지 모델이 보는 영역
]
ZONE_COLORS = {z: c for z, _, c in DISPLAY_ZONES}

# 라벨 키: b/c 모두 절단+배출(BC_detect)로 접힌다(손 습관 유지). a는 유입측.
ZONE_KEYS = {
    "a": "A_inlet",
    "b": "BC_detect",
    "c": "BC_detect",
}
ZONE_ORDER = ["A_inlet", "BC_detect"]  # CSV 기록 순서 고정

# 옛 CSV의 B_cut_center / C_outlet 라벨은 읽을 때 BC_detect로 접는다.
LEGACY_ABNORMAL_ZONES = {"B_cut_center", "C_outlet"}

WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 220)


def sec_to_hms(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def resolve_args():
    """argv[1]을 session_key 또는 영상 경로로 해석하고, 출력 CSV 경로를 정한다.

    프록시(14_make_proxy.py 산출물)가 있으면 배경 영상으로 프록시를 쓴다.
    프록시는 원본과 프레임 수·fps가 같으므로 라벨 시각이 그대로 원본에 적용된다.
    """
    if len(sys.argv) < 2:
        print(__doc__)
        print(f"등록된 session_key: {', '.join(VIDEOS)}")
        sys.exit(1)

    target = sys.argv[1]
    if target in VIDEOS:
        video_path = VIDEOS[target]
        default_csv = CUT_EVENTS.get(target, LABELS_DIR / f"cut_events_{target}.csv")
        proxy = video_proxy(target)
    else:
        video_path = os.path.abspath(target)
        stem = os.path.splitext(os.path.basename(video_path))[0]
        default_csv = LABELS_DIR / f"cut_events_{stem}.csv"
        proxy = None

    out_csv = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else default_csv

    if proxy and proxy.exists():
        print(f"프록시 사용: {proxy.name} (라벨 시각은 원본 기준으로 동일)")
        return str(proxy), str(out_csv)
    if target in VIDEOS:
        print("프록시 없음 -> 원본으로 진행(무거움). 14_make_proxy.py로 프록시를 만들면 가벼워집니다.")
    return str(video_path), str(out_csv)


def zone_label(mk):
    """마킹의 zone 집합을 CSV/화면용 문자열로.

    ZONE_ORDER 밖의 값(예: Excel로 적은 '폐기')도 지우지 않고 뒤에 붙인다. 자동저장은 파일 전체를
    다시 쓰므로, 여기서 빠지면 사람이 남긴 표시가 사라진다(12·eval은 zone으로 이상/제외를 판정).
    """
    known = [z for z in ZONE_ORDER if z in mk["zones"]]
    return ",".join(known + sorted(mk["zones"] - set(ZONE_ORDER)))


def load_existing(out_csv, fps):
    """이미 만들어둔 CSV가 있으면 이어서 작업할 수 있게 읽어온다.

    시각은 frame_idx(정수)를 우선 사용한다. Excel로 고친 CSV는 timestamp_hms의 '시(hour)'가
    빠지지만(예: 01:10.6) 정수 컬럼은 그대로다(12_add_session_data.py와 같은 방식).
    frame_idx 컬럼이 없던 옛 CSV(cut_events.csv 등)는 timestamp_hms에서 계산한다.
    """
    if not os.path.exists(out_csv):
        return []
    marks = []
    with open(out_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if str(row.get("frame_idx") or "").strip():
                frame_idx = int(row["frame_idx"])
                sec = frame_idx / fps
            elif row.get("timestamp_hms"):
                h, m, s = row["timestamp_hms"].strip().split(":")
                sec = int(h) * 3600 + int(m) * 60 + float(s)
                frame_idx = round(sec * fps)
            else:
                continue
            zones = {z.strip() for z in (row.get("zone") or "").split(",") if z.strip()}
            # 옛 B_cut_center/C_outlet 라벨은 2-zone 체계의 BC_detect로 접는다.
            if zones & LEGACY_ABNORMAL_ZONES:
                zones = (zones - LEGACY_ABNORMAL_ZONES) | {"BC_detect"}
            flagged = str(row.get("is_abnormal", "")).strip().lower() in ("1", "true", "y", "yes")
            if flagged and not zones:
                # zone 없이 이상으로만 기록된 옛 CSV. 어느 zone인지 모르므로 다시 지정해야 한다.
                print(f"  주의: {sec_to_hms(sec)} 는 zone 없이 이상으로 기록돼 있습니다. "
                      f"ABNORMAL 버튼으로 다시 지정해 주세요.")
            marks.append({"sec": sec, "frame_idx": frame_idx, "zones": zones})
    marks.sort(key=lambda x: x["sec"])
    return marks


def save_csv(out_csv, marks):
    marks.sort(key=lambda x: x["sec"])
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "timestamp_hms", "frame_idx",
                                               "is_abnormal", "zone"])
        writer.writeheader()
        for i, mk in enumerate(marks, start=1):
            writer.writerow({
                "event_id": i,
                "timestamp_hms": sec_to_hms(mk["sec"]),
                "frame_idx": mk["frame_idx"],
                "is_abnormal": "True" if mk["zones"] else "False",
                "zone": zone_label(mk),
            })
    per_zone = {z: sum(1 for m in marks if z in m["zones"]) for z in ZONE_ORDER}
    n_abn = sum(1 for m in marks if m["zones"])
    print(f"저장: {out_csv} ({len(marks)}개 이벤트, 이상 {n_abn}개 "
          f"[{', '.join(f'{z}={n}' for z, n in per_zone.items() if n)}])")


def to_display(frame, zone_polys):
    """표시 크기로 줄이고 zone A/B/C 경계를 모두 그린다.

    zone_polys는 표시 크기 기준 다각형이라 회전 사각형도 그대로 그려진다.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, DISPLAY_MAX_WIDTH / w)
    disp = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame.copy()
    for zone, letter, color in DISPLAY_ZONES:
        if zone not in zone_polys:
            continue
        poly = zone_polys[zone]
        cv2.polylines(disp, [poly], True, color, 2)
        # 글자는 가장 위쪽 꼭짓점 옆에 (회전해도 박스 밖으로 안 나가게)
        top = poly[poly[:, 1].argmin()]
        cv2.putText(disp, letter, (int(top[0]) + 6, int(top[1]) + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return disp


def highlight_zones(disp, zone_polys, zones):
    """마지막 마킹에 지정된 zone을 굵게 덧그려, 무엇을 골랐는지 화면에서 바로 보이게 한다."""
    for zone in zones:
        if zone in zone_polys:
            cv2.polylines(disp, [zone_polys[zone]], True, ZONE_COLORS[zone], 5)
    return disp


def make_info_bar(width, frame_idx, sec, speed, paused, marks, total_frames):
    """정보 띠를 별도 이미지로 만들어 돌려준다. 영상 위에 겹치지 않고 위쪽에 붙인다."""
    n_abn = sum(1 for m in marks if m["zones"])
    lines = [
        f"t={sec_to_hms(sec)}  frame={frame_idx}/{total_frames}  {speed}x{'  [PAUSED]' if paused else ''}",
        f"marks={len(marks)} (abnormal={n_abn})",
    ]
    if marks:
        last = marks[-1]
        state = f"ABNORMAL [{zone_label(last)}]" if last["zones"] else "normal"
        lines.append(f"last: {sec_to_hms(last['sec'])} {state}")
    else:
        lines.append("zones: A=inlet(orange)  B=cut+outlet(yellow)")
    lines.append("space=play/pause  m=mark  b/c=abnormal  n=normal  u=undo  q=quit (autosaved)")

    bar = np.zeros((20 + 26 * len(lines), width, 3), np.uint8)
    for i, text in enumerate(lines):
        color = RED if (i == 2 and marks and marks[-1]["zones"]) else WHITE
        cv2.putText(bar, text, (12, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return bar


def main():
    video_path, out_csv = resolve_args()
    print(f"영상 : {video_path}")
    print(f"출력 : {out_csv}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError("영상에서 fps를 읽을 수 없습니다.")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"fps={fps:.2f}, total_frames={total_frames}, 길이={sec_to_hms(total_frames / fps)}")

    # 다각형은 표시 크기 기준으로 미리 만들어 둔다 (프레임마다 다시 계산할 필요 없음)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    disp_scale = min(1.0, DISPLAY_MAX_WIDTH / src_w)
    disp_w, disp_h = int(src_w * disp_scale), int(src_h * disp_scale)

    zone_polys = {}
    print("zone (화면에 사각형으로 표시):")
    for zone, letter, _color in DISPLAY_ZONES:
        try:
            zone_polys[zone] = load_zone_polygon(zone, disp_w, disp_h)
        except KeyError as e:
            print(f"  {letter} {zone:15} 불러오기 실패 — 표시하지 않습니다: {e}")
            continue
        rot = load_zone_rotated(zone)
        shape = f"회전 {rot[2]:+.1f}도" if rot else "축 정렬"
        print(f"  {letter} {zone:15} {shape}")

    marks = load_existing(out_csv, fps)
    if marks:
        print(f"기존 CSV에서 {len(marks)}개 이벤트를 읽어 이어서 작업합니다.")
        for i, mk in enumerate(marks, start=1):
            state = f"이상 [{zone_label(mk)}]" if mk["zones"] else "정상"
            print(f"  {i}. {sec_to_hms(mk['sec'])} (frame {mk['frame_idx']}) - {state}")

    speed_idx = DEFAULT_SPEED_IDX
    paused = False
    running = True
    frame_idx = 0
    shown_idx = 0
    back_buf = deque(maxlen=BACK_BUFFER)  # (frame_idx, display_frame)
    back_pos = 0  # 0이면 현재 프레임, 양수면 buffer에서 그만큼 과거

    def autosave():
        """마킹이 바뀔 때마다 즉시 파일에 반영(크래시로 유실 방지)."""
        if marks:
            save_csv(out_csv, marks)

    def do_action(action):
        """키 입력에 대응하는 단일 동작 처리기. 마킹 변경 시 즉시 자동저장한다."""
        nonlocal paused, back_pos, speed_idx, running, frame_idx, disp
        if action == "quit":
            running = False
        elif action == "toggle_pause":
            paused = not paused
            back_pos = 0
        elif action == "mark":
            marks.append({"sec": shown_idx / fps, "frame_idx": shown_idx, "zones": set()})
            print(f"  [mark {len(marks)}] {sec_to_hms(shown_idx / fps)} (frame {shown_idx})")
            autosave()
        elif action.startswith("zone:"):
            if marks:
                marks[-1]["zones"].symmetric_difference_update({action[5:]})  # 재선택 시 해제
                state = f"ABNORMAL [{zone_label(marks[-1])}]" if marks[-1]["zones"] else "normal"
                print(f"  [mark {len(marks)}] -> {state}")
                autosave()
        elif action == "normal":
            if marks:
                marks[-1]["zones"].clear()
                print(f"  [mark {len(marks)}] -> normal")
                autosave()
        elif action == "undo":
            if marks:
                removed = marks.pop()
                print(f"  취소: {sec_to_hms(removed['sec'])}")
                autosave()
        elif action == "faster":
            speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)
        elif action == "slower":
            speed_idx = max(speed_idx - 1, 0)
        elif action == "step_back":
            paused = True
            back_pos = min(back_pos + 1, len(back_buf) - 1)
        elif action == "step_fwd":
            paused = True
            if back_pos > 0:
                back_pos -= 1
            else:  # 버퍼 맨 앞이면 다음 프레임을 새로 디코딩
                ok, frame = cap.read()
                if ok:
                    disp = to_display(frame, zone_polys)
                    back_buf.append((frame_idx, disp))
                    frame_idx += 1
        elif action == "save":
            autosave()

    # 키 -> action (zone 키 a/b/c와 ESC는 아래에서 따로 처리)
    keymap = {ord(" "): "toggle_pause", ord("m"): "mark", ord("n"): "normal",
              ord("u"): "undo", ord("]"): "faster", ord("["): "slower",
              ord(","): "step_back", ord("."): "step_fwd", ord("s"): "save",
              ord("q"): "quit"}

    window = "mark cut events"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    print("\n재생 시작. 창을 클릭해 포커스를 준 뒤 키로 조작하세요. 마킹은 자동저장됩니다.\n")

    disp = None
    while running:
        if not paused and back_pos == 0:
            speed = SPEEDS[speed_idx]
            for _ in range(speed - 1):  # grab만 하면 디코딩 비용이 낮아 빨리감기가 빨라진다
                if not cap.grab():
                    break
                frame_idx += 1
            ok, frame = cap.read()
            if not ok:
                print("영상 끝에 도달했습니다.")
                paused = True
            else:
                disp = to_display(frame, zone_polys)
                back_buf.append((frame_idx, disp))
                frame_idx += 1

        if disp is None:
            continue

        if back_pos > 0:
            shown_idx, shown = back_buf[len(back_buf) - 1 - back_pos]
        else:
            shown_idx, shown = (back_buf[-1] if back_buf else (frame_idx, disp))

        frame_view = shown.copy()
        if marks and marks[-1]["zones"]:
            highlight_zones(frame_view, zone_polys, marks[-1]["zones"])
        info_bar = make_info_bar(frame_view.shape[1], shown_idx, shown_idx / fps,
                                 SPEEDS[speed_idx], paused, marks, total_frames)
        cv2.imshow(window, np.vstack([info_bar, frame_view]))  # 띠를 영상 위에 붙임(가리지 않음)

        # 일시정지 중에는 화면이 고정이라 waitKey(0)로 블로킹해 CPU를 아낀다(busy-loop 방지).
        wait_ms = 0 if (paused and back_pos == 0) else max(1, int(1000 / fps / SPEEDS[speed_idx]))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key != 255:
            if key == 27:  # ESC = 종료 (자동저장돼 있음)
                running = False
            elif 0 < key < 128 and chr(key) in ZONE_KEYS:
                do_action("zone:" + ZONE_KEYS[chr(key)])
            elif key in keymap:
                do_action(keymap[key])

    cap.release()
    cv2.destroyAllWindows()

    autosave()
    if marks:
        print(f"종료. {len(marks)}개 이벤트가 {out_csv}에 저장돼 있습니다.")
    else:
        print("마킹된 이벤트가 없습니다.")


if __name__ == "__main__":
    main()
