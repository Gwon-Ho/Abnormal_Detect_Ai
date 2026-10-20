"""BC_detect(절단+배출) crop 데이터로 PatchCore(DINOv2 백본) 학습.

학습 데이터는 12_add_session_data.py가 만든 dataset/zone_crops/BC_detect/normal.
PatchCore는 정상만으로 memory bank를 만든다. 이상 crop은 저장하지 않으므로(SAVE_ABNORMAL=False),
성능 평가(persistence)는 09_realtime_inference_demo.py가 held-out 영상에서 직접 수행한다.

abnormal 폴더가 있으면(직접 넣은 경우) fit 후 AUROC test까지 하고, 없으면 fit만 한다.
"""
import collections
import datetime
import json
import os

import torch
import torchvision.transforms.v2 as T

from anomalib.data import Folder
from anomalib.data.utils.split import ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing.pre_processor import PreProcessor
from config import PATCHCORE_ROOT, RESULTS_ROOT, zone_crop_dir
from timm.layers import resample_abs_pos_embed

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
# 2026-08-05: 큰 B∪C 크롭에서 작은 잔재(ev11)가 518 리사이즈로 뭉개져 못 잡히는 문제 →
# 입력을 1036(14의 74배)으로 올려 작은 잔재가 더 많은 패치를 얻게 한다. 단 패치 수가 4배(37²→74²)라
# coreset·VRAM 부담이 크게 늘어(8GB에서 OOM 위험) 서버/coreset 비율 조정이 필요할 수 있다.
IMG_SIZE = 1036
TARGET_ZONE = "BC_detect"  # 절단·배출 통합 탐지영역 (B∪C)
DATA_ROOT = zone_crop_dir(TARGET_ZONE)


def main():
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pre_processor = PreProcessor(transform=transform)

    model = Patchcore(
        backbone=BACKBONE,
        layers=LAYERS,
        pre_trained=True,
        pre_processor=pre_processor,
    )

    # DINOv2 pos_embed는 518(37x37)에 고정돼 있어, IMG_SIZE가 518이 아니면(예: 1036=74x74)
    # 격자에 맞게 보간해야 forward가 통과한다(안 하면 pos_embed 크기 불일치로 크래시).
    # 2026-08-27 검증: 200장@1036에서 노치 국소화가 518보다 집중되고 반사 distractor가 억제됨.
    if IMG_SIZE != 518:
        grid = IMG_SIZE // 14
        vit = model.model.feature_extractor.feature_extractor.model
        for mod in model.modules():
            if hasattr(mod, "strict_img_size"):
                mod.strict_img_size = False
        vit.pos_embed = torch.nn.Parameter(
            resample_abs_pos_embed(vit.pos_embed, new_size=(grid, grid),
                                   num_prefix_tokens=vit.num_prefix_tokens),
            requires_grad=False)
        print(f"pos_embed 보간 -> {tuple(vit.pos_embed.shape)} (격자 {grid}x{grid})", flush=True)

    # abnormal 폴더에 이미지가 있으면 test까지, 없으면 fit만 (정상만으로 memory bank 구성).
    abnormal_dir = DATA_ROOT / "abnormal"
    has_abnormal = abnormal_dir.is_dir() and any(abnormal_dir.iterdir())
    normal_count = len(list((DATA_ROOT / "normal").iterdir()))
    print(f"정상 {normal_count}장, 이상 폴더: {'있음' if has_abnormal else '없음 -> fit만 수행'}", flush=True)

    folder_kwargs = dict(
        name="hanwha_bc_detect",
        root=str(DATA_ROOT),
        normal_dir="normal",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=4,
        seed=42,
    )
    if has_abnormal:
        folder_kwargs.update(
            abnormal_dir="abnormal",
            normal_split_ratio=0.2,
            val_split_mode=ValSplitMode.SAME_AS_TEST,  # test 전체를 val과 공유
        )
    datamodule = Folder(**folder_kwargs)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    engine = Engine(
        accelerator=accelerator,
        devices=1,
        default_root_dir=str(RESULTS_ROOT),
        enable_progress_bar=False,  # Windows cp949 콘솔에서 rich 진행바 렌더링 시 UnicodeEncodeError 방지
    )

    print("=== fit (memory bank 구성) ===", flush=True)
    engine.fit(datamodule=datamodule, model=model)

    auroc = None
    if has_abnormal:
        print("=== test (AUROC) ===", flush=True)
        results = engine.test(datamodule=datamodule, model=model)
        print(results, flush=True)
        if results and isinstance(results, list):
            auroc = results[0].get("image_AUROC")
    else:
        print("=== 완료: 평가는 09로 held-out 영상에서 수행하세요 ===", flush=True)

    record_run_info(model, normal_count, has_abnormal, auroc)


def latest_version_dir():
    """anomalib이 방금 만든 최신 vN 디렉토리를 찾는다."""
    vdirs = [p for p in PATCHCORE_ROOT.glob("v*") if p.is_dir()]
    return max(vdirs, key=lambda p: p.stat().st_mtime) if vdirs else None


def record_run_info(model, normal_count, has_abnormal, auroc):
    """학습 조건을 run_info.json으로 남기고 latest 심볼릭 링크를 갱신한다.

    v3~v6이 로그 coreset 크기로 역산해야 겨우 식별됐던 문제를 방지한다.
    """
    vdir = latest_version_dir()
    if vdir is None:
        print("경고: 학습 결과 디렉토리를 못 찾아 run_info를 남기지 못했습니다.", flush=True)
        return

    # 세션 구성: 파일명 접두사(d01, d01_0234 ...)로 집계
    normal_dir = DATA_ROOT / "normal"
    per_session = collections.Counter(p.name.split("_event")[0] for p in normal_dir.iterdir())

    # memory bank(coreset) 크기 — 모델 식별의 핵심 지표
    coreset = None
    try:
        coreset = int(model.model.memory_bank.shape[0])
    except Exception:
        pass

    info = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "target_zone": TARGET_ZONE,
        "data_root": str(DATA_ROOT),
        "normal_count": normal_count,
        "per_session": dict(sorted(per_session.items())),
        "coreset_size": coreset,
        "backbone": BACKBONE,
        "layers": LAYERS,
        "img_size": IMG_SIZE,
        "has_abnormal": has_abnormal,
        "image_AUROC": auroc,
        "note": "이상 crop 미저장(SAVE_ABNORMAL=False). 평가는 09로 held-out 영상에서 수행.",
    }
    (vdir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"run_info 기록: {vdir / 'run_info.json'}", flush=True)

    # latest 심볼릭 링크를 이번 버전으로 갱신
    latest = PATCHCORE_ROOT / "latest"
    try:
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        os.symlink(vdir, latest, target_is_directory=True)
        print(f"latest -> {vdir.name}", flush=True)
    except OSError as e:
        print(f"경고: latest 링크 갱신 실패({e}). 09의 CKPT 경로를 수동 확인하세요.", flush=True)


if __name__ == "__main__":
    main()
