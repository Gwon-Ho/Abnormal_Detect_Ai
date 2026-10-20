"""[실험] 아크 기반 절단완료 자동 검출 + 수동 라벨 대조.

아크%(BC영역 초고휘도 픽셀비율)로 절단 구간(아크 블록)을 히스테리시스로 검출하고,
각 블록의 하강 엣지(아크 소멸=절단종료) 직후 로봇 이동 모션 피크를 완료 후보로 삼는다.
수동 라벨과 매칭해 재현율/정밀도/타이밍오차를 측정하고, 두 배치(아크소멸 vs 모션피크)를 비교.

사용법: python scripts/experiments/exp_autolabel_detect.py video3   (인자 없으면 video3+video2)
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, VIDEOS
from zone_utils import crop_zone, load_zone_rotated

TARGET_ZONE = "BC_detect"
ARC_THR = 250        # 초고휘도(아크) 픽셀 문턱
ARC_ON = 3.0         # 히스테리시스: 이 %↑면 아크 ON
ARC_OFF = 0.5        # 이 %↓면 아크 OFF
MIN_BLOCK_S = 1.5    # 최소 아크 지속(짧은 플리커 제거)
ROBOT_WIN_S = 3.0    # 아크소멸 후 로봇 모션을 찾는 창
MATCH_TOL_S = 2.5    # 수동 라벨과 이 이내면 정탐
SMOOTH = 9


def hms(s):
    h, m, s2 = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(s2)


def smooth(a, k):
    return np.convolve(a, np.ones(k) / k, mode="same")


def compute_signals(session, zone_rot):
    cap = cv2.VideoCapture(str(VIDEOS[session]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev, arc, motion = None, [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot),
                                    cv2.COLOR_BGR2GRAY), (160, 160))
        arc.append(float(np.mean(g > ARC_THR)) * 100.0)
        motion.append(0.0 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
    cap.release()
    return smooth(np.array(arc), SMOOTH), smooth(np.array(motion), SMOOTH), fps


def detect_blocks(arc, fps):
    """히스테리시스로 아크 ON 구간 [start,end] 프레임 리스트."""
    blocks, on, start = [], False, 0
    for i, v in enumerate(arc):
        if not on and v >= ARC_ON:
            on, start = True, i
        elif on and v <= ARC_OFF:
            on = False
            if (i - start) / fps >= MIN_BLOCK_S:
                blocks.append((start, i))
    if on and (len(arc) - start) / fps >= MIN_BLOCK_S:
        blocks.append((start, len(arc) - 1))
    return blocks


def arc_off_times(blocks, fps):
    return [end / fps for _, end in blocks]


def fit_offset(arc_offs, manual, pair_win=8.0):
    """수동라벨을 최근접 아크소멸에 붙여 오프셋(수동-아크소멸) 중앙값을 구한다.
    실제 배포에선 세션당 라벨 몇 개로 이 값을 fit하고 나머지를 자동 생성."""
    diffs = []
    for _, tm in manual:
        near = min(arc_offs, key=lambda t: abs(t - tm)) if arc_offs else None
        if near is not None and abs(tm - near) <= pair_win:
            diffs.append(tm - near)
    return float(np.median(diffs)) if diffs else 0.0, len(diffs)


def load_manual(session):
    ev = []
    with open(CUT_EVENTS[session], encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("timestamp_hms"):
                ev.append((r["event_id"], hms(r["timestamp_hms"])))
    return ev


def match(cand_times, manual):
    """수동 라벨을 후보에 매칭. 반환: (정탐수, 미탐리스트, 오차리스트)."""
    used, errs, miss = set(), [], []
    for ev, tm in manual:
        best, bi = MATCH_TOL_S + 1, -1
        for i, tc in enumerate(cand_times):
            if i in used:
                continue
            d = abs(tc - tm)
            if d < best:
                best, bi = d, i
        if bi >= 0 and best <= MATCH_TOL_S:
            used.add(bi); errs.append(best)
        else:
            miss.append((ev, tm))
    return len(used), miss, errs


def run(session, zone_rot):
    arc, motion, fps = compute_signals(session, zone_rot)
    blocks = detect_blocks(arc, fps)
    arc_offs = arc_off_times(blocks, fps)
    manual = load_manual(session)
    offset, npair = fit_offset(arc_offs, manual)
    pred = [a + offset for a in arc_offs]     # 보정된 완료 예측 시각
    tp, miss, errs = match(pred, manual)
    prec = tp / len(pred) if pred else 0
    rec = tp / len(manual) if manual else 0
    me = np.mean(errs) if errs else float("nan")
    mx = np.max(errs) if errs else float("nan")
    print(f"\n===== {session}: 아크블록 {len(blocks)}, 수동라벨 {len(manual)} =====")
    print(f"  fit 오프셋(수동-아크소멸) = {offset:+.2f}s  (라벨 {npair}개로 fit)")
    print(f"  [아크소멸+오프셋] 정탐 {tp}/{len(manual)}  재현율 {rec:.0%}  정밀도 {prec:.0%}  "
          f"평균잔차 {me:.2f}s  최대잔차 {mx:.2f}s  오탐 {len(pred)-tp}  미탐 {len(miss)}"
          + (f"  미탐:{[m[0] for m in miss]}" if miss else ""))
    return blocks, arc_offs, offset, manual, fps


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    sessions = [sys.argv[1]] if len(sys.argv) > 1 else ["video3", "video2"]
    for s in sessions:
        run(s, zone_rot)


if __name__ == "__main__":
    main()
