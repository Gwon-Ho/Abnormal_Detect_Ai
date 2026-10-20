"""프로젝트 전역 경로 상수.

모든 경로는 이 파일 위치(scripts/)의 상위 디렉토리를 PROJECT_ROOT로 잡아 상대적으로 유도한다.
스크립트마다 절대경로를 하드코딩하면 파일을 옮길 때마다 전부 깨지므로 여기서만 관리한다.

사용법:
    from config import DATASET_ROOT, FRAMES_CSV
    # 문자열이 필요한 API(cv2 등)에는 str()로 감싸서 전달
    cap = cv2.VideoCapture(str(VIDEOS["video3"]))
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- 입력 영상 / 절단완료 이벤트 ---------------------------------------------
# 두 dict의 key(session_key)는 서로 대응한다. 09/11/12 스크립트가 이 key로 짝을 찾는다.
#
# D01_* 원본은 하이크비전 NVR 내보내기 파일로, 모두 2560x1920 / 20fps / 약 66~76분이다.
# 파일명 숫자는 NVR 시계 기준 녹화 시작 시각(YYYYMMDDHHMMSS)이며, NVR 시계가 설정돼 있지 않아
# 날짜는 전부 2004-01-01로 찍힌다. 실제로는 00:00~09:44에 걸친 하나의 연속 녹화 구간이다.
# 원본 위치: G:\Gwon_Ho\홍권호 연구원 자료\한화오션 CCTV (D01 10개 + D02 10개)
# 각 mp4 옆의 동명 .txt는 NVR 이벤트 로그(cp949)로, 영상과 함께 test_video/에 복사해 두었다.
VIDEO_DIR = PROJECT_ROOT / "test_video"
VIDEOS = {
    # D01 = 배출측 뷰 (Zone C 좌표가 이 시야 기준)
    "d01": VIDEO_DIR / "D01_20040101011856.mp4",        # NVR 01:18:56, 75.5분 (기존 학습 세션)
    "d01_0234": VIDEO_DIR / "D01_20040101023424.mp4",   # NVR 02:34:24, 66.3분
    "d01_0340": VIDEO_DIR / "D01_20040101034044.mp4",   # NVR 03:40:44, 73.3분
    "d01_0602": VIDEO_DIR / "D01_20040101060231.mp4",   # NVR 06:02:31
    "d01_0831": VIDEO_DIR / "D01_20040101083101.mp4",   # NVR 08:31:01
    # 재인코딩본 (1440x1080 / 30fps). 원본 D01 중 어느 구간인지는 기록이 남아있지 않다.
    "video2": VIDEO_DIR / "mode_test_video_30fps.mp4",
    "video3": VIDEO_DIR / "model_test_video_30fps_2.mp4",
}
VIDEO_PROXY_DIR = VIDEO_DIR / "proxy"   # 14_make_proxy.py 출력: 라벨링용 저해상도 영상


def video_proxy(session_key):
    """세션의 프록시 영상 경로 (없을 수도 있음). 원본과 파일명(stem)이 같다."""
    return VIDEO_PROXY_DIR / f"{VIDEOS[session_key].stem}.mp4"


# 라벨(cut_events CSV, 수작업 목록)은 labels/에 모아 git으로 이력을 관리한다.
# 11(수동 마킹)은 cut_events_<key>.csv, auto_label은 cut_events_<영상stem>_auto.csv로 여기에 쓴다.
LABELS_DIR = PROJECT_ROOT / "labels"
CUT_EVENTS = {
    "d01": LABELS_DIR / "cut_events.csv",
    "video2": LABELS_DIR / "cut_events_test.csv",
    "video3": LABELS_DIR / "cut_events_test3.csv",
    # 신규 세션은 11_mark_cut_events.py가 아래 경로로 만들어 준다.
    "d01_0234": LABELS_DIR / "cut_events_d01_0234.csv",
    "d01_0340": LABELS_DIR / "cut_events_d01_0340.csv",
    "d01_0602": LABELS_DIR / "cut_events_d01_0602.csv",
    "d01_0831": LABELS_DIR / "cut_events_d01_0831.csv",
}

# --- 카메라 시야별 보정값 (calib/) --------------------------------------------
# zone 좌표·참고 이미지·토치 템플릿은 모두 특정 카메라 시야/해상도 기준이라 한곳에 둔다.
CALIB_DIR = PROJECT_ROOT / "calib"

# --- zone 정의 ---------------------------------------------------------------
ZONE_CONFIG = CALIB_DIR / "zone_config.yaml"
# 08_define_zones.py 배경 이미지. 원래 파일명은 "배출부 잔재걸침 .png"(확장자 앞 공백 포함)였다.
ZONE_REFERENCE_IMAGE = CALIB_DIR / "zone_reference.png"

# --- 데이터셋 ----------------------------------------------------------------
DATASET_ROOT = PROJECT_ROOT / "dataset"

# 현행 파이프라인: 11(라벨링) -> 12(zone crop) -> 07(학습)
# zone별로 나뉘어 있어 Zone A/B로 확장해도 구조가 그대로다.
ZONE_CROPS_DIR = DATASET_ROOT / "zone_crops"                      # 12 출력: <zone>/{normal,abnormal}


def zone_crop_dir(zone_key: str):
    """해당 zone의 crop 데이터셋 경로 (예: dataset/zone_crops/C_outlet)."""
    return ZONE_CROPS_DIR / zone_key


# --- 구 파이프라인 산출물 (01~06, 10) -----------------------------------------
# D01 한 세션을 수작업으로 훑던 시절의 것. 축 정렬 crop 기준이라 현행 학습에는 쓰지 않는다.
# 되돌아볼 일이 있을 수 있어 지우지 않고 남겨 둔다.
FRAMES_DIR = DATASET_ROOT / "frames"                              # 01 출력: 원본 해상도
FRAMES_RESIZED_DIR = DATASET_ROOT / "frames_resized"              # 02 출력: 1280x960
FRAMES_ZONEC_DIR = DATASET_ROOT / "frames_zoneC"                  # 04 출력: zone C 전체 crop
FRAMES_ZONEC_STABLE_DIR = DATASET_ROOT / "frames_zoneC_stable"    # 06/10 출력 (구 학습셋)
FRAMES_ZONEC_SAMPLE_DIR = DATASET_ROOT / "frames_zoneC_sample"
METADATA_DIR = DATASET_ROOT / "metadata"
FRAMES_CSV = METADATA_DIR / "frames.csv"

# --- 결과 --------------------------------------------------------------------
RESULTS_ROOT = PROJECT_ROOT / "results"
# 07의 datamodule 이름(hanwha_bc_detect)에 따라 anomalib이 여기에 vN 폴더를 만든다.
# 옛 hanwha_zoneC(v3~v6)는 축정렬 Zone C 기준의 레거시라 여기서 참조하지 않는다.
PATCHCORE_ROOT = RESULTS_ROOT / "Patchcore" / "hanwha_bc_detect"
# latest는 최신 학습 버전을 가리키는 NTFS 심볼릭 링크 (07이 학습 후 갱신)
LATEST_CKPT = PATCHCORE_ROOT / "latest" / "weights" / "lightning" / "model.ckpt"
INFERENCE_RUNS_DIR = RESULTS_ROOT / "inference_runs"

LOGS_DIR = PROJECT_ROOT / "logs"

# --- 관찰 창 -----------------------------------------------------------------
# 절단완료(뷰 열림) 후 관찰할 프레임 수. 잔재 이상은 절단 직후 바로 발생하므로 짧게 본다.
# 학습 데이터 추출(12)·실시간 검증(09)·헤드리스 평가(15)가 모두 이 값을 공유한다.
# 2026-08-26: 기존 2초(09/15)·5초(12) → 10프레임. 2026-08-28: 20프레임으로 확대(사용자).
# D01 원본 20fps 기준 1초, 재인코딩본 30fps 기준 약 0.67초.
POST_FRAMES = 20

# --- 절단완료 검출용 토치 홈 템플릿 ------------------------------------------
# mark_torch_roi.py가 완료 프레임에서 '토치가 홈에 온 모습' 영역을 저장. auto_label이 매 프레임
# 이 템플릿과 픽셀 비교(matchTemplate)해 토치 홈 도착=절단완료를 판정. 카메라/해상도별로 다시 지정.
TORCH_TEMPLATE = CALIB_DIR / "torch_template.png"       # 잘라낸 토치 홈 영역 이미지
TORCH_TEMPLATE_META = CALIB_DIR / "torch_template.json"  # {roi:[x,y,w,h], source, frame_w, frame_h}

# --- 임시 산출물 -------------------------------------------------------------
# 라벨링 목록/갤러리 HTML 등 중간 산출물. 세션별 임시 폴더에 두면 세션 종료 시 유실되므로
# 프로젝트 안에 둔다 (실제로 stable_frames_raw.txt를 이렇게 잃었다).
SCRATCH_DIR = PROJECT_ROOT / "scratch"
# 06 입력: 수동 라벨링한 안정 상태 frame_idx. 손으로 만든 라벨이라 scratch가 아닌 labels/에 둔다.
STABLE_FRAMES_LIST = LABELS_DIR / "stable_frames_raw.txt"
GALLERY_DATA_JS = SCRATCH_DIR / "gallery_data.js"                 # 05 출력
