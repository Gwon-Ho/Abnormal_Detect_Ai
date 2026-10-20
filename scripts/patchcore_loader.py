"""저장된 PatchCore(DINOv2) 체크포인트를 해상도 무관하게 로드하는 공용 헬퍼.

DINOv2 pos_embed는 518(37x37=1370)에 고정돼 있어, 1036(74x74=5477)으로 학습한 체크포인트는
anomalib 기본 load_from_checkpoint로 불러오면 pos_embed 크기 불일치로 실패한다. 이 헬퍼는
체크포인트의 pos_embed 토큰 수로 학습 해상도를 역산해, 필요하면 모델을 그 격자로 보간한 뒤
state_dict를 assign 방식으로 대입한다(memory_bank 등 빈 버퍼도 크기 무관하게 채워짐).

518 체크포인트도 그대로 동작하므로 09/15 어디서든 이걸 쓰면 된다.
반환: (model.eval().to(device), img_size)
"""
import math

import torch
import torchvision.transforms.v2 as T
from anomalib.models import Patchcore
from anomalib.pre_processing.pre_processor import PreProcessor
from timm.layers import resample_abs_pos_embed

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LAYERS = ["blocks.5", "blocks.11"]
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def load_patchcore(ckpt_path, device):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # pos_embed 토큰 수(1 + grid^2)로 학습 해상도 역산
    pe_key = next(k for k in sd if k.endswith("pos_embed"))
    grid = int(math.isqrt(sd[pe_key].shape[1] - 1))
    img_size = grid * 14

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=_MEAN, std=_STD),
    ])
    model = Patchcore(backbone=BACKBONE, layers=LAYERS, pre_trained=True,
                      pre_processor=PreProcessor(transform=transform))

    if img_size != 518:
        vit = model.model.feature_extractor.feature_extractor.model
        for mod in model.modules():
            if hasattr(mod, "strict_img_size"):
                mod.strict_img_size = False
        vit.pos_embed = torch.nn.Parameter(
            resample_abs_pos_embed(vit.pos_embed, new_size=(grid, grid),
                                   num_prefix_tokens=vit.num_prefix_tokens),
            requires_grad=False)

    # assign=True: memory_bank(빈 버퍼->N), pos_embed 등 크기가 달라도 그대로 대입
    model.load_state_dict(sd, strict=False, assign=True)
    return model.to(device).eval(), img_size
