"""녹화기에서 받은 CCTV 영상(하이크비전 PS)에서 절단 완료 시점을 자동 라벨링하고, 완료 프레임 1장을
원본 해상도 전체 화면으로 저장한다. 판정(정상/이상)은 사람이 이미지를 보고 한다.

auto_label.py는 영상 전체를 매 프레임 디코딩해 1,500시간 분량엔 며칠이 걸린다. 여기서는
  1) 키프레임(2.5초 간격)만 디코딩해 아크(절단) 블록을 찾고 (screen_cctv와 같은 방식)
  2) 블록마다 아크가 끝나는 부근 15초만 매 프레임 디코딩해 완료 시점을 찾는다 (auto_label과 같은 규칙:
     토치 홈 템플릿 → 움직임 정착 → 고정 오프셋, 다음 절단까지 9초 미만이면 같은 형상 중간 면으로 제외).
구간 디코딩은 '시간'이 아니라 키프레임의 '바이트 위치'로 들어간다. 이 영상들은 pts가 튀어서 시간 이동을
믿을 수 없기 때문이다. 각 키프레임 앞의 HEVC VPS(00 00 01 40 01)를 세면 키프레임 순서와 정확히 맞는다
(2026-11-23, 4개 파일에서 개수 차이 0).

아크는 BC 영역과 화면 전체를 함께 본다(screen_cctv.frame_arc). 카메라가 컬러↔흑백(야간) 모드를 바꾸는 순간
화면 전체가 하얗게 날아가 BC만 보면 아크로 오인했고, 그 자리에 엉뚱한 완료 이벤트가 생겼다(2026-12-02).
BC 밖도 같이 밝으면 아크에서 빼고, 흑백 모드가 낀 이벤트는 note에 '검토요망(흑백모드)'로 표시한다.

출력(<--out>, 기본 <영상 폴더>/라벨링):
  images/<영상 이름>/<영상 이름>_ev0001.jpg   완료 프레임(원본 해상도 전체 화면)
  csv/<영상 이름>.csv                         파일별 이벤트(12·eval과 같은 frame_idx·zone 열 포함)
  전체목록.csv                                모든 이벤트(사람 검토용)
  _label_cache.json                           처리 기록(다시 실행하면 새 파일만 처리)

사용법:
    python scripts/label_cctv.py <영상 폴더> [--workers 14] [--stage SSD폴더 --stage-gb 60]
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import auto_label as AL
import screen_cctv as S
from zone_utils import load_zone_rotated

FPS = 20.0                 # 녹화기 원본(D01 카메라) 프레임률
WIN_PRE_KF = 1             # 마지막 아크 키프레임보다 이만큼 앞 키프레임부터 디코딩
WIN_POST_S = 25.0          # 마지막 아크 키프레임 뒤로 이만큼 디코딩(아크 끝 + 완료 탐색 AL.COMPLETION_SEARCH_S를 덮음)
SMALL_W, SMALL_H = 640, 480
VPS = b"\x00\x00\x01\x40\x01"
PACK = b"\x00\x00\x01\xba"
CACHE_NAME = "_label_cache.json"
# 판정 방식이 바뀌면 올린다. 캐시에 다른 버전으로 기록된 파일은 다시 처리한다.
# 2: 화면 전체 노출 현상(흑백 전환) 거르기 + 흑백 모드 표시
# 3: 토치 본체만 자른 템플릿 + 흐림 비교(AL.torch_match), 완료 탐색 12→20초
LABEL_VER = 3


PES_VIDEO = b"\x00\x00\x01\xe0"
PTS_WRAP_S = 2 ** 33 / 90000                 # MPEG pts 한 바퀴(약 26.5시간)


def _pes_pts(buf, vps_at):
    """VPS 앞 비디오 PES 머리말의 pts(초). 없으면 None."""
    pes = buf.rfind(PES_VIDEO, 0, vps_at)
    if pes < 0 or pes + 14 > len(buf) or not (buf[pes + 7] >> 7) & 1:
        return None
    b = buf[pes + 9:pes + 14]
    pts = ((b[0] >> 1) & 7) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1
    return pts / 90000


def align_offsets(offs, kf_pts):
    """키프레임 위치와 키프레임을 pts로 짝짓는다. 개수가 같으면 순서대로, 다르면(파일 끝 잘린 키프레임 등으로
    하나씩 어긋난 사례, 2026-11-24) pts가 맞는 것끼리만 잇고 나머지는 None."""
    if len(offs) == len(kf_pts):
        return [o for o, _ in offs]

    def close(a, b):
        d = abs(a - b) % PTS_WRAP_S
        return min(d, PTS_WRAP_S - d) < 0.02

    out, j = [None] * len(kf_pts), 0
    for i, p in enumerate(kf_pts):
        k = j
        while k < len(offs) and k <= j + 3 and not (offs[k][1] is not None and close(offs[k][1], p)):
            k += 1
        if k < len(offs) and k <= j + 3:
            out[i] = offs[k][0]
            j = k + 1
    return out


def keyframe_offsets(path, skip):
    """키프레임마다 (그 키프레임이 들어 있는 PS 팩의 시작 바이트 위치, pts초) — 키프레임 순서와 같은 순서."""
    out, base, tail = [], skip, b""
    chunk = 64 * 1024 * 1024
    with open(path, "rb") as f:
        f.seek(skip)
        while True:
            b = f.read(chunk)
            if not b:
                break
            buf = tail + b
            start = base - len(tail)
            i = buf.find(VPS)
            while i >= 0:
                pack = buf.rfind(PACK, 0, i)
                pos = start + (pack if pack >= 0 else i)
                if not out or pos > out[-1][0]:
                    out.append((pos, _pes_pts(buf, i)))
                i = buf.find(VPS, i + 1)
            tail = buf[-4096:]                    # 경계에 걸친 VPS·팩 시작을 놓치지 않게
            base += len(b)
    return out


def arc_blocks(kf):
    """아크 키프레임을 블록 [(첫 키프레임 번호, 마지막 키프레임 번호)]으로 묶는다(screen_cctv와 같은 기준)."""
    blocks = []
    for i, (t, a) in enumerate(kf):
        if a < S.ARC_ON:
            continue
        if blocks and t - kf[blocks[-1][1]][0] <= S.BLOCK_GAP_S:
            blocks[-1][1] = i
        else:
            blocks.append([i, i])
    return [tuple(b) for b in blocks]


def torch_setup():
    """토치 홈 템플릿(원본 해상도)과, 원본에서 잘라 올 탐색 영역 [x0,y0,w0,h0](±TORCH_MARGIN).
    축소 화면에서 비교하면 일치도가 기준(0.85)에 못 미쳐 대부분 예비 방법으로 넘어갔다(2026-11-23 검증).
    그래서 디코딩 때 이 영역만 원본 해상도로 함께 받아 auto_label과 같은 조건으로 비교한다."""
    tmpl, roi, (mw, mh) = AL.load_torch_template()
    if tmpl is None:
        return None
    x, y, w, h = roi
    m = AL.TORCH_MARGIN
    # 좌표·크기를 짝수로 맞춘다. 원본이 yuv420이라 홀수면 ffmpeg crop이 한 줄 줄여 프레임 경계가 어긋난다
    # (높이 179가 178로 나와 매 프레임 밀린 사례, 2026-11-23).
    x0, y0 = max(0, x - m) // 2 * 2, max(0, y - m) // 2 * 2
    x1, y1 = min(mw, x + w + m), min(mh, y + h + m)
    w0, h0 = (x1 - x0 + 1) // 2 * 2, (y1 - y0 + 1) // 2 * 2
    return tmpl, [x0, y0, w0, h0]


def decode_window(path, offset, n_frames, torch_cfg, zone_rot):
    """offset(바이트)의 키프레임부터 n_frames를 디코딩해 프레임별 아크%·움직임·토치 매칭·흑백 여부를 돌려준다.
    한 번의 디코딩으로 축소 화면(640×480)과 토치 탐색 영역(원본 해상도)을 위아래로 붙여 받는다."""
    ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-threads", "2",
          "-skip_initial_bytes", str(offset), "-i", str(path), "-frames:v", str(n_frames)]
    if torch_cfg:
        tmpl, (x0, y0, w0, h0) = torch_cfg
        vf = (f"[0:v]split=2[a][b];[a]scale={SMALL_W}:{SMALL_H}[s];"
              f"[b]crop={w0}:{h0}:{x0}:{y0},pad={SMALL_W}:{h0}:0:0[t];[s][t]vstack=inputs=2")
        rows = SMALL_H + h0
        cmd = ff + ["-filter_complex", vf]
    else:
        tmpl, rows = None, SMALL_H
        cmd = ff + ["-vf", f"scale={SMALL_W}:{SMALL_H}"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = SMALL_W * rows * 3
    arc, motion, torch, bw, prev = [], [], [], [], None
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, np.uint8).reshape(rows, SMALL_W, 3)
        frame = img[:SMALL_H]
        a, is_bw, g = S.frame_arc(frame, zone_rot, (160, 160))   # 화면 전체 노출 현상은 아크 0
        arc.append(a)
        bw.append(is_bw)
        motion.append(0.0 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
        if tmpl is not None:
            reg = cv2.cvtColor(img[SMALL_H:, :w0], cv2.COLOR_BGR2GRAY)
            torch.append(AL.torch_match(reg, tmpl))
    p.wait()
    sm = lambda a: AL.smooth(np.array(a), AL.SMOOTH)       # noqa: E731  auto_label과 같은 평활
    return sm(arc), sm(motion), (sm(torch) if tmpl is not None else None), np.array(bw, bool)


def save_frame(path, offset, index, out_jpg):
    """offset 키프레임부터 index번째 프레임을 원본 해상도 JPG로 저장."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-threads", "2",
           "-skip_initial_bytes", str(offset), "-i", str(path),
           "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-q:v", "2", str(out_jpg)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_jpg.exists()


def label_file(path, stem, out_dir, zone_rot, torch_cfg):
    """한 영상의 절단 완료 이벤트 목록. 각 이벤트의 완료 프레임은 out_dir/images에 저장."""
    kf, _, skip, kf_pts = S.keyframe_arc(path, zone_rot, raw_pts=True)
    raw = keyframe_offsets(path, skip)
    offs = align_offsets(raw, kf_pts)
    n_none = sum(o is None for o in offs)
    if n_none > max(3, len(kf) // 100):
        raise RuntimeError(f"키프레임 위치 짝짓기 실패: 위치 {len(raw)}개 / 키프레임 {len(kf)}개, 미매칭 {n_none}개")
    blocks = arc_blocks(kf)
    events, merged = [], 0
    for bi, (i0, i1) in enumerate(blocks):
        nxt = blocks[bi + 1][0] if bi + 1 < len(blocks) else None
        # 같은 형상의 중간 면(다음 절단까지 9초 미만) → 라벨 제외(auto_label 규칙).
        # 키프레임으로 잰 간격은 실제 간격보다 0~5초 길다. 그래서 이 값이 9초 미만이면 실제도 미만이라 바로
        # 제외하고, 이상이면 디코딩한 구간에서 다음 아크 시작 프레임을 찾아 정확한 간격으로 다시 본다.
        if nxt is not None and kf[nxt][0] - kf[i1][0] < AL.GAP_MERGE_S:
            merged += 1
            continue
        ws = max(0, i1 - WIN_PRE_KF)
        while ws > 0 and offs[ws] is None:       # 위치를 못 짝지은 키프레임이면 그 앞 키프레임에서 시작
            ws -= 1
        if offs[ws] is None:
            continue
        n = int(round((kf[i1][0] - kf[ws][0] + WIN_POST_S) * FPS))
        arc, motion, torch, bw = decode_window(path, offs[ws], n, torch_cfg, zone_rot)
        if len(arc) == 0:
            continue
        on = np.nonzero(arc >= AL.ARC_OFF)[0]
        e = 0
        if len(on):                               # 아크가 꺼지는 첫 프레임
            after = np.nonzero(arc[on[0]:] <= AL.ARC_OFF)[0]
            e = on[0] + (after[0] if len(after) else len(arc) - 1 - on[0])
        again = np.nonzero(arc[e:] >= AL.ARC_ON)[0]
        if len(again) and again[0] / FPS < AL.GAP_MERGE_S:
            merged += 1                           # 정확히 재 보니 다음 아크가 9초 안에 시작 → 중간 면
            continue
        nxt_idx = int(e + again[0]) if len(again) else (
            int(round((kf[nxt][0] - kf[ws][0]) * FPS)) if nxt is not None else None)
        t_c, method = AL.find_completion(motion, torch, e, FPS, nxt_idx, AL.DEFAULT_OFFSET)
        k = min(int(round(t_c * FPS)), len(arc) - 1)
        t_file = kf[ws][0] + k / FPS
        ev_id = len(events) + 1
        jpg = out_dir / "images" / stem / f"{stem}_ev{ev_id:04d}.jpg"
        ok = save_frame(path, offs[ws], k, jpg)
        arc_dur = kf[i1][0] - kf[i0][0] + S.KF_NOMINAL_S
        events.append({"event_id": ev_id, "t_s": round(t_file, 2), "frame_idx": int(round(t_file * FPS)),
                       "arc_dur_s": round(arc_dur, 1), "method": method,
                       "bw": bool(bw[:k + 1].any()),     # 마지막 아크~완료 프레임 사이에 흑백 모드가 끼었는지
                       "image": str(jpg.relative_to(out_dir)) if ok else ""})
    return {"events": events, "blocks": len(blocks), "merged": merged, "keyframes": len(kf)}


def hms(sec):
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--stage", default=None, help="SSD 임시 폴더(원본이 외장 HDD일 때)")
    ap.add_argument("--stage-gb", type=float, default=60.0)
    args = ap.parse_args()

    folder = Path(args.folder)
    out_dir = Path(args.out) if args.out else folder / "라벨링"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / CACHE_NAME
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    zone_rot = load_zone_rotated(AL.TARGET_ZONE)
    torch_cfg = torch_setup()

    files = sorted(p for p in folder.rglob("*.mp4") if p.is_file() and out_dir not in p.parents)
    todo = []
    for p in files:
        key, size = str(p.relative_to(folder)), p.stat().st_size
        c = cache.get(key, {})
        if c.get("size") != size or c.get("ver") != LABEL_VER:
            todo.append((p, key, size))
    print(f"영상 {len(files)}개 중 처리할 파일 {len(todo)}개, 동시 {args.workers}개", flush=True)

    lock, space = threading.Lock(), threading.Condition()
    staged, n_done, t_all = [0], [0], time.time()
    stage = Path(args.stage) if args.stage else None
    if stage:
        stage.mkdir(parents=True, exist_ok=True)
        for old in stage.glob("*.mp4"):
            if re.match(r"^L\d{4}_", old.name):
                old.unlink()

    def work(src, key, size):
        try:
            res = label_file(src, Path(key).stem, out_dir, zone_rot, torch_cfg)
            res["size"] = size
            res["ver"] = LABEL_VER
            with lock:
                n_done[0] += 1
                cache[key] = res
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[{n_done[0]}/{len(todo)}] {key}: 완료 이벤트 {len(res['events'])}개 "
                      f"(아크 블록 {res['blocks']}, 중간면 제외 {res['merged']}) 경과 {(time.time() - t_all) / 60:.0f}분",
                      flush=True)
        except Exception as e:
            with lock:
                n_done[0] += 1
                print(f"[{n_done[0]}/{len(todo)}] {key} 실패: {e}", flush=True)
        finally:
            if stage:
                src.unlink(missing_ok=True)
                with space:
                    staged[0] -= size
                    space.notify_all()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (p, key, size) in enumerate(todo):
            src = p
            if stage:
                with space:
                    space.wait_for(lambda: staged[0] == 0 or staged[0] + size <= args.stage_gb * 1e9)
                    staged[0] += size
                src = stage / f"L{i:04d}_{p.name}"
                shutil.copyfile(p, src)
            ex.submit(work, src, key, size)

    # 파일별 CSV와 전체 목록. 녹화기 시각은 선별 보고서의 '조각시작'에 파일 내 초를 더한 값.
    starts = {}
    rep = folder / "선별결과.csv"
    if rep.exists():
        with open(rep, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):              # 보고서는 Windows 경로(\)라 / 로 맞춰 둔다
                starts[r["파일"].replace("\\", "/")] = r.get("조각시작", "")
    from datetime import datetime, timedelta
    # review_frames.py의 검토 결과를 반영한다. 이상 → zone=BC_detect, 폐기 → zone=폐기 (12·eval과 같은 규칙).
    review, review_loc = {}, {}
    rv = out_dir / "검토결과.csv"
    if rv.exists():
        with open(rv, encoding="utf-8-sig") as f:
            rv_rows = list(csv.DictReader(f))
        review = {r["image"]: r["판정"] for r in rv_rows}
        review_loc = {r["image"]: r.get("위치", "") for r in rv_rows}
    all_rows = []
    (out_dir / "csv").mkdir(exist_ok=True)
    for key in sorted(cache):
        stem = Path(key).stem
        st = starts.get(key.replace("\\", "/"))
        st_dt = datetime.strptime(st, "%Y-%m-%d %H:%M:%S") if st else None
        rows = []
        for ev in cache[key]["events"]:
            verdict = review.get(ev["image"], "")
            rows.append({"event_id": ev["event_id"], "timestamp_hms": hms(ev["t_s"]), "frame_idx": ev["frame_idx"],
                         "is_abnormal": "True" if verdict == "이상" else "False",
                         "zone": {"이상": "BC_detect", "폐기": "폐기"}.get(verdict, ""),
                         "검토": verdict or "미검토", "이상위치": review_loc.get(ev["image"], ""),
                         "arc_dur_s": ev["arc_dur_s"], "method": ev["method"],
                         "note": "; ".join(n for n, on in (("검토요망(짧은아크)", ev["arc_dur_s"] < AL.SHORT_ARC_S),
                                                          ("검토요망(흑백모드)", ev.get("bw", False)),
                                                          ("검토요망(토치미확인)", ev["method"] != "template")) if on),
                         "녹화기시각": (st_dt + timedelta(seconds=ev["t_s"])).strftime("%Y-%m-%d %H:%M:%S")
                         if st_dt else "", "image": ev["image"]})
        with open(out_dir / "csv" / f"{stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["event_id"])
            w.writeheader()
            w.writerows(rows)
        all_rows += [{"영상": key, **r} for r in rows]
    with open(out_dir / "전체목록.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()) if all_rows else ["영상"])
        w.writeheader()
        w.writerows(all_rows)
    methods = {}
    for r in all_rows:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    print(f"\n완료: 영상 {len(cache)}개, 절단 완료 이벤트 {len(all_rows)}개 (판정 방식 {methods}), "
          f"이미지 {sum(1 for r in all_rows if r['image'])}장")
    print(f"결과: {out_dir}")


if __name__ == "__main__":
    main()
