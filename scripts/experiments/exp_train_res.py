"""[실험] 같은 정상 200장으로 IMG_SIZE만 바꿔(518 vs 1036) PatchCore 학습.

해상도 효과만 순수 분리하기 위해 데이터량·레이어·코어셋비율을 고정하고 IMG_SIZE만 바꾼다.
1036은 DINOv2 pos_embed(37x37)를 74x74로 보간해야 forward가 통과한다.
기존 870@518 배포 체크포인트(hanwha_bc_detect/latest)는 건드리지 않고 별도 폴더에 저장.

사용법: python scripts/experiments/exp_train_res.py 518   또는   python scripts/experiments/exp_train_res.py 1036
"""
import shutil
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms.v2 as T
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing.pre_processor import PreProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import RESULTS_ROOT, zone_crop_dir
from timm.layers import resample_abs_pos_embed

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
N_IMAGES = 200
CORESET_RATIO = 0.05     # 방향 확인용(0.1 대비 코어셋 시간 절반, 뱅크 축소)
SEED = 42
TARGET_ZONE = "BC_detect"
DATA_ROOT = zone_crop_dir(TARGET_ZONE)
OUT_BASE = RESULTS_ROOT / "experiments" / "res_test"


def make_subset(n):
    import random
    src = sorted((DATA_ROOT / "normal").iterdir())
    random.Random(SEED).shuffle(src)
    sub = OUT_BASE / "subset" / f"n{n}"
    normal = sub / "normal"
    if normal.exists():
        shutil.rmtree(sub)
    normal.mkdir(parents=True)
    for p in src[:n]:
        shutil.copy(p, normal / p.name)
    return sub


def resample_pos_embed(model, img_size):
    """DINOv2 pos_embed를 img_size//14 격자로 보간(1036 등 비-518 입력 대응)."""
    grid = img_size // 14
    vit = model.model.feature_extractor.feature_extractor.model
    for mod in model.modules():
        if hasattr(mod, "strict_img_size"):
            mod.strict_img_size = False
    new_pe = resample_abs_pos_embed(vit.pos_embed, new_size=(grid, grid),
                                    num_prefix_tokens=vit.num_prefix_tokens)
    vit.pos_embed = torch.nn.Parameter(new_pe, requires_grad=False)
    print(f"  pos_embed 보간 -> {tuple(vit.pos_embed.shape)} (격자 {grid}x{grid})", flush=True)


def main():
    img_size = int(sys.argv[1]) if len(sys.argv) > 1 else 518
    out_dir = OUT_BASE / f"img{img_size}"
    ckpt_path = out_dir / "model.ckpt"
    print(f"=== 해상도 실험: IMG_SIZE={img_size}, N={N_IMAGES}, coreset={CORESET_RATIO} ===", flush=True)

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    model = Patchcore(backbone=BACKBONE, layers=LAYERS, pre_trained=True,
                      coreset_sampling_ratio=CORESET_RATIO,
                      pre_processor=PreProcessor(transform=transform))
    if img_size != 518:
        resample_pos_embed(model, img_size)

    sub = make_subset(N_IMAGES)
    dm = Folder(name=f"res_{img_size}", root=str(sub), normal_dir="normal",
                train_batch_size=4, eval_batch_size=4, num_workers=4, seed=SEED)
    engine = Engine(accelerator="gpu", devices=1, default_root_dir=str(out_dir),
                    enable_progress_bar=False)

    t0 = time.time()
    print("fit 시작 (임베딩 추출 -> 코어셋)...", flush=True)
    engine.fit(datamodule=dm, model=model)
    try:
        coreset = int(model.model.memory_bank.shape[0])
    except Exception:
        coreset = None
    out_dir.mkdir(parents=True, exist_ok=True)
    engine.trainer.save_checkpoint(str(ckpt_path))
    print(f"완료: {(time.time()-t0)/60:.1f}분, coreset={coreset}", flush=True)
    print(f"체크포인트: {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
