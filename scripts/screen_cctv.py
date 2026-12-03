"""녹화기에서 통째로 받은 CCTV 영상에서 '장비가 돌아간(절단이 있는)' 파일·구간을 자동 선별한다.

키프레임(약 2.5초 간격)만 디코딩해 BC 영역의 아크(초고휘도) 비율로 절단 구간을 찾는다.
매 프레임 디코딩보다 약 60배 빠르다(75분 영상 ≈ 75초). 아크는 3~25초 이어지므로 키프레임
간격으로도 절단 블록을 놓치지 않는다(짧은 3초 아크는 일부 빠질 수 있으나 가동 판정에는 무관).

LocalPlayback이 아직 쓰고 있는 파일(최근 수정 SETTLE_S 이내)은 건너뛴다. 처리 결과는 폴더의
_screen_cache.json에 남겨, 다운로드가 이어지는 동안 다시 실행하면 새 파일만 처리한다.

사용법:
    python scripts/screen_cctv.py <영상 폴더> [--report 보고서.csv] [--workers N] [--stage SSD폴더 --stage-gb 40]
      기본 보고서: <영상 폴더>/선별결과.csv (파일별 가동 여부·절단 블록 수·가동 구간)
      --workers: 동시에 처리할 파일 수(기본 4)
      --stage  : 원본이 외장 HDD일 때 지정. 원본을 SSD 임시 폴더로 하나씩 순차 복사한 뒤 병렬 선별하고,
                 끝난 임시 사본은 바로 지운다(HDD 동시 읽기는 헤드가 오가 크게 느려지기 때문).
      --upload-to: NAS(Synology Drive) 동기화 폴더. '가동' 파일의 임시 사본을 지우는 대신 여기로 옮겨 올리고,
                 업로드 완료가 확인되면 PC 사본을 비운다(cloud_files.py). 원본은 그대로 둔다.

    예) python scripts/screen_cctv.py "G:\\...\\한화오션 CCTV_261116" --workers 14 ^
          --stage C:\\ai_dev_ws\\scratch\\cctv_stage --stage-gb 60 ^
          --upload-to "C:\\Users\\<사용자>\\연구개발_NAS\\SynologyDrive\\한화오션CCTV\\한화오션 CCTV_261116"
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from zone_utils import crop_zone, load_zone_polygon, load_zone_rotated

TARGET_ZONE = "BC_detect"
ARC_THR = 250          # 초고휘도(아크) 픽셀 문턱 — auto_label.py와 같은 기준
ARC_ON = 3.0           # 키프레임의 BC 영역 아크 비율(%)이 이 이상이면 절단 중
# 화면 전체 노출 현상 거르기. 카메라가 컬러↔흑백(야간) 모드를 바꾸는 순간 화면 전체가 1~2프레임 하얗게
# 날아가 BC 아크%가 97%까지 튄다(새벽 영상, 2026-12-02 확인). 실제 아크는 밝은 점이 BC 안에 몰려
# 'BC 밖 아크% / BC 아크%'가 작다: NAS 4구간 실측 최대 0.39(아크 시작 번쩍임 포함), 흑백 전환 순간은 2~8.
# 이 비율이 GLOBAL_RATIO 이상이면 아크가 아니라 노출 현상으로 보고 아크 0으로 둔다.
GLOBAL_RATIO = 1.0
# 흑백(야간) 모드 판별: 화면 평균 채도(HSV S). 실측 컬러 70~140, 흑백 2~4.
BW_SAT = 15.0
FRAME_W, FRAME_H = 640, 480
BLOCK_GAP_S = 6.0      # 아크 키프레임 사이가 이 이하면 같은 절단 블록
SEG_GAP_S = 300.0      # 절단 블록 사이가 이 이하면 같은 가동 구간(자재 교체·대기 포함)
SEG_PAD_S = 60.0       # 가동 구간 앞뒤 여유
SETTLE_S = 120         # 마지막 수정 후 이 시간이 지나야 다운로드 완료로 본다
KF_NOMINAL_S = 2.5     # 녹화기 키프레임 간격(20fps, GOP 50)
KF_GAP_MAX_S = 30.0    # 키프레임 간격이 이보다 크거나 음수면 타임스탬프 튐으로 보고 KF_NOMINAL_S로 대체
FULL_CHUNK_BYTES = 4.29e9   # LocalPlayback 분할 단위(4GiB) 꽉 찬 조각. 실측 4,294,95x,xxx 바이트
CACHE_NAME = "_screen_cache.json"


def file_start(path):
    """파일명의 14자리 시각(YYYYMMDDhhmmss)을 녹화 시작 시각으로 쓴다. 없으면 None."""
    m = re.search(r"(\d{14})", path.stem)
    return datetime.strptime(m.group(1), "%Y%m%d%H%M%S") if m else None


def ps_offset(path):
    """첫 PS 팩 시작(00 00 01 BA) 위치. 정상 파일은 IMKH 머리말(40바이트) 바로 뒤다.
    LocalPlayback이 긴 녹화를 4GiB 단위로 자른 뒤쪽 조각은 팩 중간에서 시작해(머리말 뒤 수십만 바이트)
    ffmpeg이 'Invalid data'로 포기한다(2026-11-19 확인). 그런 파일은 이 위치부터 읽게 한다."""
    with open(path, "rb") as f:
        head = f.read(8 * 1024 * 1024)
    i = head.find(b"\x00\x00\x01\xba")
    return i if i > 64 else 0


@lru_cache(maxsize=4)
def _outside_mask(w, h):
    """w×h 프레임에서 BC 영역 밖이면 True인 마스크."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [load_zone_polygon(TARGET_ZONE, w, h)], 1)
    return m == 0


def frame_arc(frame, zone_rot, bc_size=None):
    """프레임 하나의 (BC 아크 %, 흑백 모드 여부, BC 영역 회색 이미지).
    BC 밖도 같은 비율 이상으로 밝으면 화면 전체 노출 현상(흑백 전환 등)이라 아크 0으로 돌려준다.
    bc_size를 주면 BC 영역을 그 크기로 줄여 잰다(label_cctv·auto_label은 160×160)."""
    g = cv2.cvtColor(crop_zone(frame, TARGET_ZONE, rotated=zone_rot), cv2.COLOR_BGR2GRAY)
    if bc_size:
        g = cv2.resize(g, bc_size)
    arc = float(np.mean(g > ARC_THR)) * 100.0
    if arc > 0:
        h, w = frame.shape[:2]
        full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        outside = float(np.mean(full[_outside_mask(w, h)] > ARC_THR)) * 100.0
        if outside >= GLOBAL_RATIO * arc:
            arc = 0.0
    small = frame[::4, ::4]                     # 채도는 화면 전체 평균이라 1/4로 줄여 재도 같다
    bw = float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean()) < BW_SAT
    return arc, bw, g


@lru_cache(maxsize=1)
def gpu_ffmpeg():
    """NVIDIA GPU 디코딩(NVDEC)을 쓸 수 있는 ffmpeg 경로. 못 쓰면 None.
    imageio_ffmpeg 내장판에는 CUDA가 없어, CUDA를 지원하는 시스템 ffmpeg가 PATH에 있을 때만 쓴다.
    환경변수 CCTV_GPU=0이면 끈다. A100 VM 실측(2026-12-03): 키프레임 스캔 8.6배, 구간 디코딩 CPU 부담 약 1/4."""
    if os.environ.get("CCTV_GPU", "1") == "0":
        return None
    exe = shutil.which("ffmpeg")
    if not exe or not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run([exe, "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if "cuda" in out.split() else None


def _pts_reader(p, pts):
    """showinfo가 키프레임마다 stderr로 내는 pts를 초로 모은다. pts_time(소수)은 ffmpeg 4.x가 유효숫자 6자리로
    잘라 10만 초를 넘으면 소수점이 사라지므로(2026-12-03 확인), 정수 pts × time_base로 계산한다."""
    tb = 1 / 90000                                # MPEG-PS 기본값. showinfo 설정 줄에서 실제 값을 읽는다
    for line in p.stderr:
        m = re.search(rb"config in time_base:\s*(\d+)/(\d+)", line)
        if m:
            tb = int(m.group(1)) / int(m.group(2))
            continue
        m = re.search(rb"\bpts:\s*(-?\d+)", line)
        if m:
            pts.append(int(m.group(1)) * tb)


def keyframe_arc(path, zone_rot, raw_pts=False, gpu=None):
    """키프레임마다 (영상 내 초, BC 아크 비율 %) 목록과 원본 첫 타임스탬프(pts0), 건너뛴 바이트.
    raw_pts=True면 원본 pts(초) 목록도 함께 돌려준다(label_cctv의 키프레임 바이트 위치 맞추기용).
    gpu: gpu_ffmpeg() 경로를 주면 GPU로 디코딩한다."""
    skip = ps_offset(path)
    if gpu:
        cmd = [gpu, "-hide_banner", "-loglevel", "info", "-copyts", "-skip_frame", "nokey",
               "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        vf, sync = f"scale_cuda={FRAME_W}:{FRAME_H},hwdownload,format=nv12,showinfo", ["-vsync", "passthrough"]
    else:
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "info", "-copyts",
               "-skip_frame", "nokey"]
        vf, sync = f"scale={FRAME_W}:{FRAME_H},showinfo", ["-fps_mode", "passthrough"]
    if skip:
        cmd += ["-skip_initial_bytes", str(skip)]
    cmd += ["-i", str(path), "-vf", vf] + sync + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pts = []

    def read_err():
        _pts_reader(p, pts)
    th = threading.Thread(target=read_err, daemon=True)
    th.start()

    size = FRAME_W * FRAME_H * 3
    arc = []
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(FRAME_H, FRAME_W, 3)
        arc.append(frame_arc(frame, zone_rot)[0])   # 화면 전체 노출 현상은 0
    p.wait()
    th.join()
    n = min(len(pts), len(arc))
    if not n:
        return ([], 0.0, skip, []) if raw_pts else ([], 0.0, skip)
    # 영상 내 시각은 키프레임 간격을 누적해 만든다. 원본 pts는 조각 앞 잔여 데이터나 녹화기 쪽 되감김으로
    # 크게 튈 수 있다(0.2GB 조각이 26시간으로 계산된 사례, 2026-11-19). 그런 간격은 정상 간격으로 본다.
    rel = [0.0]
    for i in range(1, n):
        d = pts[i] - pts[i - 1]
        rel.append(rel[-1] + (d if 0 < d <= KF_GAP_MAX_S else KF_NOMINAL_S))
    kf = [(rel[i], arc[i]) for i in range(n)]
    return (kf, pts[0], skip, pts[:n]) if raw_pts else (kf, pts[0], skip)


def find_blocks(kf):
    """아크 키프레임을 절단 블록 [(시작초, 끝초)]으로 묶는다."""
    blocks = []
    for t, a in kf:
        if a < ARC_ON:
            continue
        if blocks and t - blocks[-1][1] <= BLOCK_GAP_S:
            blocks[-1][1] = t
        else:
            blocks.append([t, t])
    return [tuple(b) for b in blocks]


def find_segments(blocks, duration):
    """절단 블록을 가동 구간 [(시작초, 끝초)]으로 묶는다(앞뒤 여유 포함)."""
    segs = []
    for s, e in blocks:
        if segs and s - segs[-1][1] <= SEG_GAP_S:
            segs[-1][1] = e
        else:
            segs.append([s, e])
    return [(max(0.0, s - SEG_PAD_S), min(duration, e + SEG_PAD_S)) for s, e in segs]


def screen_file(path, zone_rot):
    kf, pts0, skip = keyframe_arc(path, zone_rot)
    duration = kf[-1][0] if kf else 0.0
    blocks = find_blocks(kf)
    segs = find_segments(blocks, duration)
    return {"keyframes": len(kf), "duration_s": round(duration, 1), "blocks": len(blocks),
            "segments": [(round(s, 1), round(e, 1)) for s, e in segs],
            "operating_s": round(sum(e - s for s, e in segs), 1),
            "pts0": round(pts0, 3), "skip_bytes": skip}


def needs_rescreen(entry, size):
    """캐시가 없거나 크기가 바뀌었거나, 읽기 실패(키프레임 0)로 기록된 큰 파일이면 다시 처리."""
    if entry is None or entry["size"] != size:
        return True
    return entry["keyframes"] == 0 and size > 50e6


def hms(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--report", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage", default=None, help="SSD 임시 폴더. 지정하면 원본을 하나씩 복사해 와서 선별")
    ap.add_argument("--stage-gb", type=float, default=40.0,
                    help="임시 폴더 + 업로드 대기 파일의 PC 최대 사용량(GB)")
    ap.add_argument("--upload-to", default=None,
                    help="NAS 동기화 폴더. 지정하면 '가동' 파일을 여기로 옮겨 올리고, 업로드가 끝나면 PC 사본을 비운다"
                         "(--stage 필요)")
    args = ap.parse_args()
    if args.upload_to and not args.stage:
        ap.error("--upload-to는 --stage와 함께 써야 합니다")

    folder = Path(args.folder)
    report = Path(args.report) if args.report else folder / "선별결과.csv"
    cache_path = folder / CACHE_NAME
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    zone_rot = load_zone_rotated(TARGET_ZONE)
    files = sorted(p for p in folder.rglob("*.mp4") if p.is_file())
    now = time.time()
    pending, todo = [], []
    for p in files:
        st = p.stat()
        if now - st.st_mtime < SETTLE_S:
            pending.append(p)
            continue
        key = str(p.relative_to(folder))
        if needs_rescreen(cache.get(key), st.st_size):
            todo.append((p, key, st.st_size))
    print(f"전체 {len(files)}개 중 처리할 파일 {len(todo)}개 (이미 처리 {len(files) - len(todo) - len(pending)}개), "
          f"동시 {args.workers}개", flush=True)

    t_all = time.time()
    lock = threading.Lock()
    n_done = [0]

    def save_cache():
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

    def record(key, size, fut):
        """작업 스레드에서 호출된다. 캐시 갱신·출력은 잠금 안에서. 성공하면 결과를 돌려준다."""
        try:
            res = fut.result()
        except Exception as e:                                    # 손상 파일 하나로 전체가 멈추지 않게
            with lock:
                n_done[0] += 1
                print(f"[{n_done[0]}/{len(todo)}] {key} 실패: {e}", flush=True)
            return None
        res["size"] = size
        with lock:
            n_done[0] += 1
            cache[key] = res
            save_cache()
            print(f"[{n_done[0]}/{len(todo)}] {key} ({size / 1e9:.2f} GB): 절단 블록 {res['blocks']}개, "
                  f"가동 {res['operating_s'] / 60:.0f}분 / {res['duration_s'] / 60:.0f}분 "
                  f"(경과 {(time.time() - t_all) / 60:.0f}분)", flush=True)
        return res

    # --stage: 외장 HDD에서 여러 파일을 동시에 읽으면 헤드가 오가며 14MB/s까지 떨어진다(2026-11-19 실측).
    # 원본은 한 번에 하나씩 순차 복사(HDD가 가장 빠른 방식)하고, 선별은 SSD 임시 사본으로 병렬 처리한다.
    stage = Path(args.stage) if args.stage else None
    limit = args.stage_gb * 1e9
    space = threading.Condition()
    staged = [0]
    if stage:
        stage.mkdir(parents=True, exist_ok=True)
        for old in stage.glob("*.mp4"):                           # 이전 실행이 남긴 임시 사본만 정리
            if re.match(r"^\d{4}_", old.name):
                old.unlink()

    def free_space(size):
        with space:
            staged[0] -= size
            space.notify_all()

    def release(path, size):
        path.unlink(missing_ok=True)
        free_space(size)

    def reserve(size):
        with space:
            space.wait_for(lambda: staged[0] == 0 or staged[0] + size <= limit)
            staged[0] += size

    # --upload-to: '가동' 파일의 임시 사본을 NAS 동기화 폴더로 옮긴다(같은 C: 안이라 즉시). 외장 HDD를 한 번만
    # 읽으려는 것. 업로드가 끝나면 PC 사본을 비우고, 그때까지는 PC 사용량(staged)에 계속 포함한다.
    upload_to = Path(args.upload_to) if args.upload_to else None
    uploading = {}                                                # NAS 쪽 경로 -> (key, size)
    up_stats = {"n": 0, "bytes": 0, "t0": time.time()}
    all_queued = threading.Event()
    if upload_to:
        import cloud_files                                        # Windows 전용
        upload_to.mkdir(parents=True, exist_ok=True)
        for dst in upload_to.rglob("*.mp4"):                       # 이전 실행에서 옮겨 두고 못 비운 파일
            if cloud_files.on_disk_bytes(dst) > 0:
                key = str(dst.relative_to(upload_to))
                size = dst.stat().st_size
                uploading[dst] = (key, size)
                staged[0] += size

    def move_to_nas(tmp, key, size):
        dst = upload_to / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():                                          # 이미 올라가 있으면 임시 사본만 정리
            release(tmp, size)
            return
        shutil.move(str(tmp), str(dst))
        with lock:
            uploading[dst] = (key, size)

    def uploader():
        """업로드 완료(동기화 완료 표시 + Synology 서버 기록의 크기 일치)를 확인한 파일만 PC 사본을 비운다."""
        warned = set()
        while True:
            with lock:
                items = list(uploading.items())
            for dst, (key, size) in items:
                try:
                    if not (cloud_files.in_sync(dst) and cloud_files.uploaded_size(dst) == size):
                        continue
                    if not cloud_files.dehydrate(dst):
                        continue
                except Exception as e:
                    if dst not in warned:
                        print(f"  업로드 확인 보류 {key}: {e}", flush=True)
                        warned.add(dst)
                    continue
                with lock:
                    uploading.pop(dst, None)
                    if key in cache:
                        cache[key]["uploaded"] = hms(datetime.now())
                        save_cache()
                    up_stats["n"] += 1
                    up_stats["bytes"] += size
                    rate = up_stats["bytes"] / 1e6 / max(1.0, time.time() - up_stats["t0"])
                    print(f"  업로드 완료 {up_stats['n']}: {key} ({size / 1e9:.2f} GB, 누적 평균 {rate:.0f} MB/s)",
                          flush=True)
                free_space(size)
            with lock:
                if all_queued.is_set() and not uploading:
                    return
            time.sleep(10)

    up_thread = None
    if upload_to:
        up_thread = threading.Thread(target=uploader)
        up_thread.start()

    def after_screen(f, key, size, tmp):
        try:
            res = record(key, size, f)
            if upload_to and res and res["blocks"] > 0:
                move_to_nas(tmp, key, size)
            else:
                release(tmp, size)
        except Exception as e:                                    # 콜백 예외는 조용히 묻히므로 직접 알리고 공간을 돌려준다
            print(f"  {key} 후처리 실패: {e}", flush=True)
            if tmp.exists():
                release(tmp, size)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:     # 무거운 일은 ffmpeg 하위 프로세스가 한다
        for i, (p, key, size) in enumerate(todo):
            src = p
            if stage:
                reserve(size)
                src = stage / f"{i:04d}_{p.name}"
                shutil.copyfile(p, src)
            fut = ex.submit(screen_file, src, zone_rot)
            if stage:
                fut.add_done_callback(lambda f, k=key, s=size, c=src: after_screen(f, k, s, c))
            else:
                fut.add_done_callback(lambda f, k=key, s=size: record(k, s, f))

    if upload_to:
        # 이번 실행 전에 선별만 끝나 있던 '가동' 파일도 올린다(임시 폴더에 복사한 뒤 옮김).
        handled = {k for _, k, _ in todo}
        backlog = [k for k, r in sorted(cache.items())
                   if r["blocks"] > 0 and not r.get("uploaded") and k not in handled
                   and not (upload_to / k).exists()]
        if backlog:
            print(f"이전에 선별된 가동 파일 {len(backlog)}개 업로드 준비", flush=True)
        for j, key in enumerate(backlog):
            size = cache[key]["size"]
            reserve(size)
            tmp = stage / f"{9000 + j:04d}_{Path(key).name}"
            shutil.copyfile(folder / key, tmp)
            move_to_nas(tmp, key, size)
        all_queued.set()
        print(f"선별 끝. 업로드 대기 {len(uploading)}개 마무리 중...", flush=True)
        up_thread.join()

    # LocalPlayback은 긴 녹화를 4GiB로 나누고, 조각 파일명에는 모두 녹화 시작 시각을 붙인다(끝 일련번호 = 받은 순서).
    # 그런데 녹화기는 켜질 때마다 시계가 2004-01-01 00:00으로 돌아가 '다른 날의 별개 녹화'도 파일명 시각이 같다.
    # 그래서 앞 파일이 꽉 찬 4GiB 조각일 때만 이어지는 조각으로 보고 길이를 누적한다(작으면 그 녹화는 끝난 것).
    # (pts는 튀는 경우가 있어 쓰지 않는다)
    offset = {}
    by_rec = {}
    for key in cache:
        m = re.search(r"(\d{14})(\d*)", Path(key).stem)
        if m:
            by_rec.setdefault((str(Path(key).parent), m.group(1)), []).append((int(m.group(2) or 0), key))
    for chunks in by_rec.values():
        acc, prev_full = 0.0, False
        for _, key in sorted(chunks):
            if not prev_full:
                acc = 0.0
            offset[key] = acc
            acc += cache[key]["duration_s"]
            prev_full = cache[key]["size"] >= FULL_CHUNK_BYTES

    rows, tot_dur, tot_op, n_use = [], 0.0, 0.0, 0
    for key in sorted(cache):
        r = cache[key]
        start = file_start(Path(key))
        if start:
            start = start + timedelta(seconds=offset.get(key, 0.0))
        segs = "; ".join(
            (f"{hms(start + timedelta(seconds=s))}~{(start + timedelta(seconds=e)).strftime('%H:%M:%S')}"
             if start else f"{s:.0f}s~{e:.0f}s") for s, e in r["segments"])
        usable = r["blocks"] > 0
        n_use += usable
        tot_dur += r["duration_s"]
        tot_op += r["operating_s"]
        rows.append({"파일": key, "조각시작": hms(start) if start else "",
                     "길이_분": round(r["duration_s"] / 60, 1), "크기_GB": round(r["size"] / 1e9, 2),
                     "판정": "가동" if usable else "비가동", "절단블록": r["blocks"],
                     "가동_분": round(r["operating_s"] / 60, 1), "NAS업로드": r.get("uploaded", ""),
                     "가동구간": segs})
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["파일"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n처리 완료 {len(rows)}개 (가동 {n_use}, 비가동 {len(rows) - n_use}) — "
          f"전체 {tot_dur / 3600:.1f}시간 중 가동 {tot_op / 3600:.1f}시간")
    if pending:
        print(f"다운로드 중이라 건너뜀 {len(pending)}개: {', '.join(p.name for p in pending)}")
    print(f"보고서: {report}")


if __name__ == "__main__":
    main()
