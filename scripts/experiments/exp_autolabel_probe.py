"""[탐색] 자동 라벨링 신호 — 아크(초고휘도 플리커) + 모션(frame-diff).

도메인: 아크 튐=절단시작, 아크 소멸=절단종료, 그 직후 로봇 원위치 이동=라벨시점.
BC 영역에서 (1)초고휘도 픽셀비율=아크, (2)프레임차=모션 을 뽑아 라벨과 겹쳐 본다.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, VIDEOS
from zone_utils import crop_zone, load_zone_rotated

SESSION = "video3"
TARGET_ZONE = "BC_detect"
FPS = 30.0
T_END = 300
SMOOTH = 9
ARC_THR = 250          # 아크: 거의 포화된 초고휘도(매트한 강판은 잘 안 닿음)
OUT = r"C:\ai_dev_ws\logs\autolabel_arc.png"


def hms(s):
    h, m, s2 = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(s2)


def smooth(a, k):
    return np.convolve(a, np.ones(k) / k, mode="same")


def main():
    zone_rot = load_zone_rotated(TARGET_ZONE)
    events = []
    with open(CUT_EVENTS[SESSION], encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = hms(r["timestamp_hms"])
            if t <= T_END:
                events.append((r["event_id"], t))

    cap = cv2.VideoCapture(str(VIDEOS[SESSION]))
    prev = None
    arc, motion = [], []
    fi, nmax = 0, int(T_END * FPS)
    while fi <= nmax:
        ok, frame = cap.read()
        if not ok:
            break
        crop = crop_zone(frame, TARGET_ZONE, rotated=zone_rot)
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gs = cv2.resize(g, (160, 160))
        arc.append(float(np.mean(gs > ARC_THR)) * 100.0)   # % 초고휘도
        motion.append(0.0 if prev is None else float(np.mean(cv2.absdiff(gs, prev))))
        prev = gs
        fi += 1
    cap.release()

    arc_s = smooth(np.array(arc), SMOOTH)
    mot_s = smooth(np.array(motion), SMOOTH)
    t = np.arange(len(arc_s)) / FPS
    print(f"아크% 전체: 중앙 {np.median(arc_s):.3f}, 90%tile {np.percentile(arc_s,90):.3f}, 최대 {arc_s.max():.3f}")
    for ev, te in events:
        fe = int(round(te * FPS))
        pre = arc_s[max(0, fe - 150):fe]     # 완료 직전 5초간 아크
        print(f"  ev{ev:>2} @{te:6.1f}s: 직전5s 아크 max={pre.max():.2f}  라벨시점 아크={arc_s[min(fe,len(arc_s)-1)]:.2f} "
              f"모션={mot_s[min(fe,len(mot_s)-1)]:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    ax1.plot(t, arc_s, lw=0.8, color="#e07a1f"); ax1.set_ylabel("아크 (초고휘도 %)")
    ax2.plot(t, mot_s, lw=0.8, color="#333"); ax2.set_ylabel("모션 (frame-diff)"); ax2.set_xlabel("시간(초)")
    for ax in (ax1, ax2):
        for ev, te in events:
            ax.axvline(te, color="#d1495b", lw=1.1, alpha=0.8)
    for ev, te in events:
        ax1.text(te, ax1.get_ylim()[1] * 0.92, ev, color="#d1495b", fontsize=8, ha="center")
    ax1.set_title("video3: 아크(위)·모션(아래) vs 라벨 완료시점(빨강). 아크소멸→로봇이동→라벨 확인")
    plt.tight_layout(); plt.savefig(OUT, dpi=110)
    print("saved", OUT)


if __name__ == "__main__":
    main()
