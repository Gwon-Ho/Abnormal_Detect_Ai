"""[검토] 아크 자동검출한 절단완료 시점을 사람이 눈으로 확인하는 컨택트시트.

각 검출 완료시점의 프레임(전체 화면)을 타일로 모아 PNG 한 장으로 만든다.
- 초록 테두리: 수동 라벨과 매칭됨
- 주황 테두리: 자동만 검출(=사람이 놓쳤을 가능성)
라벨: 검출번호 / 예측완료시각 / 아크지속 / (매칭된 수동ev)

사용법: python scripts/experiments/exp_autolabel_review.py video3   (없으면 video3+video2 둘 다)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import VIDEOS
from zone_utils import load_zone_rotated
import exp_autolabel_detect as D

CELL_W = 360
COLS = 5


def build(session, zone_rot):
    arc, motion, fps = D.compute_signals(session, zone_rot)
    blocks = D.detect_blocks(arc, fps)
    arc_offs = D.arc_off_times(blocks, fps)
    manual = D.load_manual(session)
    offset, _ = D.fit_offset(arc_offs, manual)
    pred = [a + offset for a in arc_offs]
    mant = [t for _, t in manual]

    # 각 검출: 예측완료시각, 아크지속, 매칭 수동ev(있으면)
    items = []
    for i, ((bs, be), pt) in enumerate(zip(blocks, pred)):
        dur = (be - bs) / fps
        j = int(np.argmin([abs(t - pt) for t in mant])) if mant else -1
        matched = j >= 0 and abs(mant[j] - pt) <= D.MATCH_TOL_S
        items.append({"idx": i, "t": pt, "dur": dur,
                      "ev": manual[j][0] if matched else None,
                      "frame_i": int(round(pt * fps))})

    # 필요한 프레임 수집(순차 디코딩)
    wants = {it["frame_i"]: it for it in items}
    cap = cv2.VideoCapture(str(VIDEOS[session]))
    fi, need, maxf = 0, set(wants), max(wants)
    frames = {}
    while need and fi <= maxf:
        ok, fr = cap.read()
        if not ok:
            break
        if fi in wants:
            frames[fi] = fr
            need.discard(fi)
        fi += 1
    cap.release()

    # 타일 구성
    n = len(items)
    rows = (n + COLS - 1) // COLS
    ch = int(CELL_W * 3 / 4)
    pad, top = 6, 30
    W = COLS * (CELL_W + pad) + pad
    H = rows * (ch + top + pad) + pad
    canvas = np.full((H, W, 3), 25, np.uint8)
    for k, it in enumerate(items):
        r, c = divmod(k, COLS)
        x = pad + c * (CELL_W + pad)
        y = pad + r * (ch + top + pad)
        fr = frames.get(it["frame_i"])
        if fr is not None:
            th = cv2.resize(fr, (CELL_W, ch))
            canvas[y + top:y + top + ch, x:x + CELL_W] = th
        col = (90, 200, 90) if it["ev"] else (40, 140, 235)  # 초록=매칭, 주황=자동만
        cv2.rectangle(canvas, (x, y + top), (x + CELL_W, y + top + ch), col, 3)
        tag = f"#{it['idx']} {it['t']:.1f}s arc{it['dur']:.1f}s " + (f"ev{it['ev']}" if it["ev"] else "AUTO-ONLY")
        cv2.putText(canvas, tag, (x + 2, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    n_auto = sum(1 for it in items if not it["ev"])
    hdr = f"{session}: 검출 {n}개 (매칭 {n-n_auto} 초록 / 자동만 {n_auto} 주황=사람이 놓쳤을 가능성), 오프셋 {offset:+.1f}s"
    out = fr"C:\ai_dev_ws\logs\autolabel_review_{session}.png"
    cv2.imwrite(out, canvas)
    print(hdr)
    print("saved", out)


def main():
    zone_rot = load_zone_rotated(D.TARGET_ZONE)
    for s in ([sys.argv[1]] if len(sys.argv) > 1 else ["video3", "video2"]):
        build(s, zone_rot)


if __name__ == "__main__":
    main()
