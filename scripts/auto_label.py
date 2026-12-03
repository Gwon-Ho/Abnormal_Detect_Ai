"""절단완료 자동 라벨러 (아크 신호 기반). CLI + GUI 공용 코어.

BC 영역의 아크(초고휘도 플리커)로 절단 구간을 검출하고, 아크 소멸 + 로봇이동 오프셋으로
절단완료 시점을 예측해 11_mark_cut_events.py 호환 CSV로 저장한다. 검토용 컨택트시트도 만든다.

원리·검증(2026-08-26): video3 15/15 완벽, 오프셋 세션간 일정(~3.3s). 상세는 메모리 참고.

CLI:
    python scripts/auto_label.py <session_key 또는 영상경로> [옵션]
      --offset SEC / --min-arc SEC / --out PATH / --no-review / --stride N
GUI:
    python scripts/autolabel_gui.py   (이 파일의 autolabel_core를 사용)
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from config import (CUT_EVENTS, LABELS_DIR, PROJECT_ROOT, TORCH_TEMPLATE, TORCH_TEMPLATE_META,
                    VIDEOS, video_proxy)
from zone_utils import crop_zone, load_zone_rotated

TARGET_ZONE = "BC_detect"
ARC_THR = 250        # 초고휘도(아크) 픽셀 문턱 (매트한 강판·반사는 잘 안 닿음)
ARC_ON = 3.0         # 히스테리시스 ON (%)
ARC_OFF = 0.5        # 히스테리시스 OFF (%)
# 완료 판정(주 방식): 토치가 '홈'에 도달했는지 템플릿(calib/torch_template.png)과 픽셀 비교.
# torch_match(정규상관) > TORCH_MATCH_THR가 잠깐 유지되면 토치 홈 도착 = 절단완료.
# 2026-12-03: 예전 템플릿(271x157)은 대부분이 벽·바닥판이라 토치 없이 빈 배경만 보여도 0.85~0.89가 나와
# 완료가 5초 일찍 찍혔다(토치가 있을 때 0.85~0.88). 토치 본체만 자른 템플릿(88x114, NAS 영상 토치 홈 프레임
# 825장 중앙값)으로 바꾸고, 토치 표면 반사 무늬 차이(토치가 축으로 돌아간 경우)를 지우려 둘 다 흐리게 해 비교한다.
# NAS 34블록 실측: 토치 있음 최소 0.89, 빈 배경 최대 0.58, 로봇·케이블이 가림 최대 0.57.
TORCH_MATCH_THR = 0.75
TORCH_BLUR = 21      # 템플릿·탐색 영역 가우시안 흐림 크기(px, 원본 해상도 기준)
TORCH_MARGIN = 20    # 토치 위치 미세 흔들림 허용용 탐색 여유(px)
TORCH_HOLD_S = 0.425
# 아크 소멸 후 완료(토치 도착·모션 정착)를 찾는 최대 시간. NAS 실측 보통 2.2~3.7초지만, 로봇이 다른 동작을
# 하고 돌아온 경우 11.8초가 있어(2026-12-03) 12초에서 늘렸다. 다음 절단이 먼저 시작되면 거기서 끊는다.
COMPLETION_SEARCH_S = 20.0
# 폴백(템플릿 없거나 매칭 실패 시): 아크소멸 후 모션<0.6가 0.5초 유지되는 첫 시점.
# 2026-08-26 정답(D01_0602 b2 완료 3835s) 대조로 모션정착 3835.3s 확인.
MOTION_SETTLE_THR = 0.6
SETTLE_HOLD_S = 0.5
# 다음 절단까지 간격이 이보다 짧으면 '같은 형상의 중간 면'(예: 2차 뒷면→앞면)으로 보고 라벨 제외.
# 마지막 면만 완료. 실측: 같은형상 면전환 5.8초 vs 다른 절단 최소 12.8초라 9초로 분리(사용자 확인).
GAP_MERGE_S = 9.0
MIN_BLOCK_S = 1.5    # 최소 아크 지속 (플리커 제거)
SMOOTH = 9
# 아크소멸→로봇원위치 도착. 2026-08-26 모션정착(로봇 완전 정지) 실측: 정상 이벤트 중앙 3.7초
# (과거 수동라벨은 평균 3.2초로 로봇 도착 직전에 찍혀 있었음). 로봇 완전 도착에 맞춰 3.7 채택.
DEFAULT_OFFSET = 3.7
SHORT_ARC_S = 8.0     # 이 미만이면 검토요망(정상 정규절단은 14~26초, 짧으면 개입/미완료 의심)
COLS = 5
CELL_W = 360


def sec_to_hms(sec):
    h = int(sec // 3600); m = int((sec % 3600) // 60)
    return f"{h:02d}:{m:02d}:{sec % 60:05.2f}"


def hms(s):
    h, m, s2 = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(s2)


def smooth(a, k):
    return np.convolve(a, np.ones(k) / k, mode="same")


def resolve_video(target):
    """session_key 또는 경로 → (배경영상 경로, 원본stem, 수동CSV경로 or None).
    프록시가 있으면 신호계산도 프록시로(가벼움, 프레임수·시각 동일)."""
    if target in VIDEOS:
        stem = VIDEOS[target].stem
        manual = CUT_EVENTS.get(target)
        px = video_proxy(target)
        path = px if (px and px.exists()) else VIDEOS[target]
        return str(path), stem, (str(manual) if manual and os.path.exists(str(manual)) else None)
    path = os.path.abspath(target)
    stem = os.path.splitext(os.path.basename(path))[0]
    return path, stem, None


def load_torch_template():
    """저장된 토치 홈 템플릿(회색)과 roi[x,y,w,h], 지정 당시 프레임크기 반환. 없으면 (None,...)."""
    if not (TORCH_TEMPLATE.exists() and TORCH_TEMPLATE_META.exists()):
        return None, None, None
    tmpl = cv2.imread(str(TORCH_TEMPLATE), cv2.IMREAD_GRAYSCALE)
    meta = json.loads(TORCH_TEMPLATE_META.read_text(encoding="utf-8"))
    return tmpl, meta["roi"], (meta.get("frame_w"), meta.get("frame_h"))


def _scale_template(tmpl, roi, meta_wh, frame_w, frame_h):
    """지정 당시 프레임크기와 실제 프레임크기가 다르면 roi·템플릿을 비율에 맞게 스케일."""
    mw, mh = meta_wh
    if not mw or not mh or (mw == frame_w and mh == frame_h):
        return tmpl, roi
    sx, sy = frame_w / mw, frame_h / mh
    x, y, w, h = roi
    roi2 = [int(x * sx), int(y * sy), max(1, int(w * sx)), max(1, int(h * sy))]
    tmpl2 = cv2.resize(tmpl, (roi2[2], roi2[3]))
    return tmpl2, roi2


def compute_signals(video_path, zone_rot, stride=1, progress=None):
    """아크%·모션·(템플릿 있으면)토치매칭 시계열 계산. stride>1이면 표본화.
    반환: (arc, motion, torch_match|None, fps_eff, real_fps)."""
    cap = cv2.VideoCapture(video_path)
    real_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tmpl, roi, meta_wh = load_torch_template()
    tmpl_ready = tmpl is not None
    tblur = TORCH_BLUR                      # 프레임이 원본보다 작으면(프록시) 같은 비율로 줄인다
    prev, arc, motion, torch_match = None, [], [], ([] if tmpl_ready else None)
    fi = 0
    while True:
        if stride > 1:
            grabbed = True
            for _ in range(stride - 1):     # 건너뛸 프레임은 grab만(디코딩 생략)
                grabbed = cap.grab()
                if not grabbed:
                    break
                fi += 1
            if not grabbed:
                break
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot),
                                    cv2.COLOR_BGR2GRAY), (160, 160))
        arc.append(float(np.mean(g > ARC_THR)) * 100.0)
        motion.append(0.0 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
        if tmpl_ready:
            if fi == 0 or (stride > 1 and len(torch_match) == 0):
                tmpl, roi = _scale_template(tmpl, roi, meta_wh, frame.shape[1], frame.shape[0])
                if meta_wh[0]:
                    tblur = TORCH_BLUR * frame.shape[1] / meta_wh[0]
                meta_wh = (frame.shape[1], frame.shape[0])   # 이후엔 재스케일 안 함
            torch_match.append(_torch_score(frame, tmpl, roi, tblur))
        fi += 1
        if progress and total and fi % 300 < stride:
            progress(fi, total)
    cap.release()
    if progress and total:
        progress(total, total)
    return (smooth(np.array(arc), SMOOTH), smooth(np.array(motion), SMOOTH),
            (smooth(np.array(torch_match), SMOOTH) if tmpl_ready else None),
            real_fps / stride, real_fps)


def _blur(img, k):
    k = int(round(k)) | 1                   # 가우시안 커널은 홀수
    return cv2.GaussianBlur(img, (k, k), 0) if k > 1 else img


def torch_match(reg, tmpl, blur=TORCH_BLUR):
    """토치 탐색 영역(회색)에서 템플릿 정규상관 최대값(-1~1). 둘 다 blur 크기로 흐리게 해 비교한다
    (토치 표면 반사 무늬 대신 윤곽을 보게 — TORCH_MATCH_THR 설명 참고). label_cctv도 이 함수를 쓴다."""
    if reg.shape[0] < tmpl.shape[0] or reg.shape[1] < tmpl.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(_blur(reg, blur), _blur(tmpl, blur), cv2.TM_CCOEFF_NORMED).max())


def _torch_score(frame, tmpl, roi, blur=TORCH_BLUR):
    """토치 ROI 주변(여유 margin)에서 템플릿 정규상관 최대값(-1~1)."""
    x, y, w, h = roi
    H, W = frame.shape[:2]
    y0, y1 = max(0, y - TORCH_MARGIN), min(H, y + h + TORCH_MARGIN)
    x0, x1 = max(0, x - TORCH_MARGIN), min(W, x + w + TORCH_MARGIN)
    reg = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return torch_match(reg, tmpl, blur)


def detect_blocks(arc, fps_eff):
    blocks, on, start = [], False, 0
    for i, v in enumerate(arc):
        if not on and v >= ARC_ON:
            on, start = True, i
        elif on and v <= ARC_OFF:
            on = False
            if (i - start) / fps_eff >= MIN_BLOCK_S:
                blocks.append((start, i))
    if on and (len(arc) - start) / fps_eff >= MIN_BLOCK_S:
        blocks.append((start, len(arc) - 1))
    return blocks


def fit_offset(arc_offs, manual_csv, pair_win=8.0):
    """수동CSV가 있으면 (수동-아크소멸) 중앙값으로 오프셋 자동보정. 없으면 기본값."""
    if not manual_csv or not os.path.exists(manual_csv):
        return DEFAULT_OFFSET, 0
    manual = []
    with open(manual_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("timestamp_hms"):
                manual.append(hms(r["timestamp_hms"]))
    diffs = [tm - min(arc_offs, key=lambda t: abs(t - tm))
             for tm in manual if arc_offs and abs(tm - min(arc_offs, key=lambda t: abs(t - tm))) <= pair_win]
    return (float(np.median(diffs)), len(diffs)) if diffs else (DEFAULT_OFFSET, 0)


def find_completion(motion, torch_match, e, fps_eff, next_start, fallback_off):
    """아크소멸(e) 후 절단완료 시점을 초로 반환. (1)토치 홈 템플릿 매칭 우선, (2)모션 정착 폴백,
    (3)둘 다 실패 시 아크소멸+고정오프셋. 반환: (시각초, 방식['template'|'motion'|'offset'])."""
    limit = min(len(motion), next_start if next_start is not None else len(motion),
                e + int(COMPLETION_SEARCH_S * fps_eff))
    # 1) 토치 홈 도착: torch_match > THR가 잠깐 유지되는 첫 시점
    if torch_match is not None:
        hold = max(1, int(TORCH_HOLD_S * fps_eff))
        j = e
        while j + hold <= limit:
            if np.all(np.asarray(torch_match[j:j + hold]) > TORCH_MATCH_THR):
                return j / fps_eff, "template"
            j += 1
    # 2) 모션 정착 폴백
    hold = max(1, int(SETTLE_HOLD_S * fps_eff))
    j = e
    while j + hold <= limit:
        if np.all(np.asarray(motion[j:j + hold]) < MOTION_SETTLE_THR):
            return j / fps_eff, "motion"
        j += 1
    return e / fps_eff + fallback_off, "offset"


def autolabel_core(video_path, zone_rot, manual_csv=None, offset=None, stride=1, progress=None):
    """자동 라벨링 코어. 아크 블록마다 체크포인트(병합 안 함) — 잔재는 각 절단 후 발생 가능.
    완료 앵커 = 토치 홈 템플릿 매칭(주), 모션정착(폴백). 다음 절단까지 매우 짧으면 중간면 제외.
    반환: dict(cands, real_fps, merged, methods={template,motion,offset})."""
    arc, motion, torch_match, fps_eff, real_fps = compute_signals(video_path, zone_rot, stride, progress)
    blocks = detect_blocks(arc, fps_eff)
    off = offset if offset is not None else DEFAULT_OFFSET
    cands, merged = [], 0
    methods = {"template": 0, "motion": 0, "offset": 0}
    for idx, (s, e) in enumerate(blocks):
        nxt = blocks[idx + 1][0] if idx + 1 < len(blocks) else None
        if nxt is not None and (nxt - e) / fps_eff < GAP_MERGE_S:
            merged += 1                    # 다음 절단이 매우 빨리 옴 = 같은 형상 중간 면 → 라벨 제외
            continue
        t, method = find_completion(motion, torch_match, e, fps_eff, nxt, off)
        methods[method] += 1
        cands.append({"t": t, "dur": (e - s) / fps_eff})
    return {"cands": cands, "real_fps": real_fps, "merged": merged, "methods": methods}


def write_csv(out_csv, cands, real_fps, short_arc=SHORT_ARC_S):
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "timestamp_hms", "frame_idx",
                                          "is_abnormal", "zone", "arc_dur_s", "note"])
        w.writeheader()
        for i, c in enumerate(cands, 1):
            w.writerow({"event_id": i, "timestamp_hms": sec_to_hms(c["t"]),
                        "frame_idx": int(round(c["t"] * real_fps)), "is_abnormal": "False",
                        "zone": "", "arc_dur_s": f"{c['dur']:.1f}",
                        "note": "검토요망(짧은아크)" if c["dur"] < short_arc else ""})


def make_contact_sheet(video_path, cands, real_fps, zone_rot, out_png, short_arc=SHORT_ARC_S):
    wants = {int(round(c["t"] * real_fps)): c for c in cands}
    cap = cv2.VideoCapture(video_path)
    fi, need, maxf, frames = 0, set(wants), (max(wants) if wants else 0), {}
    while need and fi <= maxf:
        ok, fr = cap.read()
        if not ok:
            break
        if fi in wants:
            frames[fi] = fr; need.discard(fi)
        fi += 1
    cap.release()

    n = len(cands); rows = max(1, (n + COLS - 1) // COLS)
    ch = int(CELL_W * 3 / 4); pad, top = 6, 24
    canvas = np.full((rows * (ch + top + pad) + pad, COLS * (CELL_W + pad) + pad, 3), 25, np.uint8)
    for k, c in enumerate(cands):
        r, cc = divmod(k, COLS)
        x = pad + cc * (CELL_W + pad); y = pad + r * (ch + top + pad)
        fr = frames.get(int(round(c["t"] * real_fps)))
        if fr is not None:
            canvas[y + top:y + top + ch, x:x + CELL_W] = cv2.resize(fr, (CELL_W, ch))
        short = c["dur"] < short_arc
        col = (40, 140, 235) if short else (90, 200, 90)   # 주황=검토요망, 초록=정규
        cv2.rectangle(canvas, (x, y + top), (x + CELL_W, y + top + ch), col, 3)
        cv2.putText(canvas, f"#{k+1} {sec_to_hms(c['t'])} arc{c['dur']:.1f}s"
                    + ("  REVIEW" if short else ""),
                    (x + 2, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_png, canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--offset", type=float, default=None)
    ap.add_argument("--min-arc", type=float, default=SHORT_ARC_S)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-review", action="store_true")
    args = ap.parse_args()

    video_path, stem, manual_csv = resolve_video(args.target)
    out_csv = args.out or str(LABELS_DIR / f"cut_events_{stem}_auto.csv")
    print(f"영상: {video_path}")

    zone_rot = load_zone_rotated(TARGET_ZONE)
    res = autolabel_core(video_path, zone_rot, manual_csv, args.offset, args.stride,
                         progress=lambda d, t: print(f"  ...{d}/{t}", end="\r", flush=True))
    cands, real_fps = res["cands"], res["real_fps"]
    write_csv(out_csv, cands, real_fps, args.min_arc)

    n_short = sum(1 for c in cands if c["dur"] < args.min_arc)
    m = res["methods"]
    print(f"\n검출 {len(cands)}개 (검토요망 {n_short}개, 중간면 제외 {res['merged']}개)")
    print(f"완료판정: 템플릿 {m['template']} / 모션폴백 {m['motion']} / 오프셋폴백 {m['offset']}")
    print(f"CSV 저장: {out_csv}")
    for i, c in enumerate(cands, 1):
        flag = "  ← 검토요망(짧은아크)" if c["dur"] < args.min_arc else ""
        print(f"  #{i:>2} {sec_to_hms(c['t'])}  arc {c['dur']:4.1f}s{flag}")

    if not args.no_review:
        out_png = str(PROJECT_ROOT / "logs" / f"autolabel_review_{stem}.png")
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        make_contact_sheet(video_path, cands, real_fps, zone_rot, out_png, args.min_arc)
        print(f"컨택트시트: {out_png} (초록=정규절단, 주황=검토요망)")

    print(f"\n검토·수정:  python scripts/11_mark_cut_events.py {args.target} {out_csv}")


if __name__ == "__main__":
    main()
