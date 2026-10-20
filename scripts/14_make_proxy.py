"""라벨링용 저해상도 프록시 영상을 만든다.

원본(2560x1920 HEVC)을 그대로 라벨링하면 64배속 디코딩에서 CPU가 과부하된다.
가로 640px로 줄인 프록시를 만들어 두면 픽셀 수가 ~16배 줄어 디코딩이 훨씬 가볍다.
프레임 수·fps·타임스탬프는 원본과 동일하게 유지하므로, 프록시에서 찍은 절단완료 시각을
원본에 그대로 적용할 수 있다 (crop·학습은 여전히 원본으로 한다).

프록시는 test_video/proxy/<원본이름>.mp4 로 저장된다.
11_mark_cut_events.py는 프록시가 있으면 자동으로 프록시를 배경으로 쓴다.

주의: 원본과 프레임 수가 어긋나면 라벨 시각이 밀리므로, 인코딩 후 프레임 수를 검증한다.

사용법:
    conda activate ai
    python scripts/14_make_proxy.py [session_key ...]   # 지정 세션만
    python scripts/14_make_proxy.py                      # VIDEOS 전체
"""
import subprocess
import sys

import cv2
from config import VIDEO_DIR, VIDEOS

PROXY_DIR = VIDEO_DIR / "proxy"
PROXY_WIDTH = 640          # 가로 목표 폭 (세로는 비율 유지)
CRF = 28                   # 화질(낮을수록 고화질/큰용량). 라벨링용이라 28로 충분


def ffmpeg_exe():
    """ffmpeg 실행 파일 경로를 찾는다. PATH -> imageio-ffmpeg 번들 순으로 시도."""
    from shutil import which
    exe = which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def make_proxy_ffmpeg(exe, src, dst):
    # -vf scale: 가로 PROXY_WIDTH, 세로 -2(비율유지, 2의 배수). fps/프레임수는 유지.
    cmd = [exe, "-y", "-i", str(src),
           "-vf", f"scale={PROXY_WIDTH}:-2",
           "-c:v", "libx264", "-crf", str(CRF), "-preset", "veryfast",
           "-an", str(dst)]
    print("  ffmpeg 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def make_proxy_opencv(src, dst):
    """ffmpeg CLI가 없을 때의 대비책. 순차 디코딩하며 축소해 다시 쓴다 (느리지만 확실)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = PROXY_WIDTH
    out_h = int(round(h * PROXY_WIDTH / w / 2) * 2)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
        n += 1
        if n % 5000 == 0:
            print(f"    {n} 프레임...")
    cap.release()
    writer.release()
    return n


def main():
    keys = sys.argv[1:] or list(VIDEOS)
    unknown = [k for k in keys if k not in VIDEOS]
    if unknown:
        print(f"알 수 없는 session_key: {unknown}\n등록된 키: {', '.join(VIDEOS)}")
        sys.exit(1)

    PROXY_DIR.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_exe()
    print(f"ffmpeg CLI: {exe or '없음 -> OpenCV 폴백(느림)'}")

    for key in keys:
        src = VIDEOS[key]
        dst = PROXY_DIR / f"{src.stem}.mp4"
        print(f"\n[{key}] {src.name} -> {dst}")
        if dst.exists():
            if frame_count(dst) == frame_count(src):
                print("  이미 있고 프레임 수 일치 -> 건너뜀")
                continue
            print("  기존 프록시 프레임 수 불일치 -> 다시 만듭니다")

        src_n = frame_count(src)
        if exe:
            make_proxy_ffmpeg(exe, src, dst)
        else:
            make_proxy_opencv(src, dst)

        dst_n = frame_count(dst)
        status = "OK" if dst_n == src_n else f"불일치! (원본 {src_n} vs 프록시 {dst_n})"
        print(f"  프레임 수: 원본 {src_n}, 프록시 {dst_n} -> {status}")
        if dst_n != src_n:
            print("  경고: 프레임 수가 달라 라벨 시각이 밀릴 수 있습니다. 이 프록시는 쓰지 마세요.")


if __name__ == "__main__":
    main()
