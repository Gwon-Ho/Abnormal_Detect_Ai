"""[실험] FastFlow(wide_resnet50_2, 512) 학습 — PatchCore와 비교용.

FastFlow는 memory bank가 없고 정상 분포를 신경망(정규화 흐름)으로 직접 학습한다.
coreset 선별이 없어 VRAM·시간 부담이 PatchCore보다 훨씬 적다.
같은 BC_detect crop(dataset/zone_crops/BC_detect/normal)으로 학습한다.

결과 체크포인트: results/experiments/fastflow/ 아래.
"""
import sys
from pathlib import Path

import torch
import torchvision.transforms.v2 as T

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Fastflow
from anomalib.pre_processing.pre_processor import PreProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import RESULTS_ROOT, zone_crop_dir

BACKBONE = "wide_resnet50_2"
IMG_SIZE = 512
MAX_EPOCHS = 50
TARGET_ZONE = "BC_detect"
DATA_ROOT = zone_crop_dir(TARGET_ZONE)
OUT_ROOT = RESULTS_ROOT / "experiments" / "fastflow"


def main():
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pre_processor = PreProcessor(transform=transform)

    model = Fastflow(backbone=BACKBONE, pre_trained=True, flow_steps=8,
                     pre_processor=pre_processor)

    normal_count = len(list((DATA_ROOT / "normal").iterdir()))
    print(f"FastFlow 학습: backbone={BACKBONE}, img={IMG_SIZE}, epochs={MAX_EPOCHS}, 정상 {normal_count}장", flush=True)

    datamodule = Folder(
        name="bc_detect_fastflow",
        root=str(DATA_ROOT),
        normal_dir="normal",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=4,
        seed=42,
    )

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    engine = Engine(
        accelerator=accelerator, devices=1,
        max_epochs=MAX_EPOCHS,
        default_root_dir=str(OUT_ROOT),
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        # 정상 데이터만 있어 검증 AUROC를 못 구하므로 검증을 끈다(흐름 학습엔 불필요).
        limit_val_batches=0.0,
        check_val_every_n_epoch=10**9,
    )

    print("=== fit (정규화 흐름 학습) ===", flush=True)
    engine.fit(datamodule=datamodule, model=model)

    # 검증을 껐으므로 체크포인트를 직접 저장한다.
    ckpt_path = OUT_ROOT / "weights" / "model.ckpt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    engine.trainer.save_checkpoint(str(ckpt_path))
    print(f"체크포인트 저장: {ckpt_path}", flush=True)
    print("=== FastFlow 학습 완료 ===", flush=True)


if __name__ == "__main__":
    main()
