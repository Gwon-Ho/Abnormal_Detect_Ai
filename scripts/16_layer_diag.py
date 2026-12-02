"""DINOv2 블록(레이어)별로 실제 결함(TP) vs 자재 얼룩 오탐(FP) vs 정상(TN)이
feature 공간에서 얼마나 잘 갈리는지 진단한다.

15_evaluate_headless.py가 저장해 둔 시각화 jpg의 왼쪽 "Image" 패널(=실제 모델에 들어간
crop)을 그대로 재사용해 추가 영상 디코딩 없이 여러 레이어에서 정상 참조 대비
최근접 거리(patchcore와 동일 컨셉)를 비교한다.

사용법:
    conda activate ai-dev
    python scripts/16_layer_diag.py
"""
import random
from pathlib import Path

import timm
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from timm.layers import resample_abs_pos_embed

from config import INFERENCE_RUNS_DIR, zone_crop_dir

EVAL_RUN_DIR = INFERENCE_RUNS_DIR / "eval_20260827_054646"
NORMAL_DIR = zone_crop_dir("BC_detect") / "normal"

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
CANDIDATE_LAYERS = [1, 3, 5, 7, 9, 11]  # 0-indexed block idx (총 12개 블록)
IMG_SIZE = 518  # 진단용. 학습(1036)보다 낮춰 속도 확보 (grid 37x37)
N_NORMAL_REF = 60  # 정상 참조 이미지 수

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def build_transform(img_size):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=_MEAN, std=_STD),
    ])


def to_tensor(pil_img, transform, device):
    x = T.functional.pil_to_tensor(pil_img).unsqueeze(0)
    return transform(x).to(device)


def load_left_panel(path):
    """저장된 [원본|히트맵|마스크] 3분할 jpg에서 왼쪽 원본 패널만 crop."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    panel_w = w // 3
    return img.crop((0, 0, panel_w, h))


def find_query_images():
    items = []
    for session_dir in sorted(EVAL_RUN_DIR.iterdir()):
        if not session_dir.is_dir():
            continue
        for p in sorted(session_dir.glob("*.jpg")):
            outcome = p.name.split("_")[0]
            event = p.name.split("_event")[1].split("_score")[0]
            items.append((session_dir.name, event, outcome, p))
    return items


def register_hooks(vit, layers):
    feats = {}
    handles = []
    for idx in layers:
        def hook(module, inp, out, idx=idx):
            feats[idx] = out
        handles.append(vit.blocks[idx].register_forward_hook(hook))
    return feats, handles


def patch_tokens(feat, num_prefix):
    return feat[0, num_prefix:, :]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    vit = timm.create_model(BACKBONE, pretrained=True).to(device).eval()
    grid = IMG_SIZE // 14
    if IMG_SIZE != 518:
        vit.pos_embed = torch.nn.Parameter(
            resample_abs_pos_embed(vit.pos_embed, new_size=(grid, grid),
                                   num_prefix_tokens=vit.num_prefix_tokens),
            requires_grad=False)

    feats, handles = register_hooks(vit, CANDIDATE_LAYERS)
    transform = build_transform(IMG_SIZE)

    normal_paths = sorted(NORMAL_DIR.glob("*.jpg")) + sorted(NORMAL_DIR.glob("*.png"))
    random.seed(0)
    normal_sample = random.sample(normal_paths, min(N_NORMAL_REF, len(normal_paths)))
    print(f"정상 참조 {len(normal_sample)}장으로 레이어별 bank 구축 중...")

    bank = {idx: [] for idx in CANDIDATE_LAYERS}
    with torch.no_grad():
        for p in normal_sample:
            x = to_tensor(Image.open(p).convert("RGB"), transform, device)
            vit.forward_features(x)
            for idx in CANDIDATE_LAYERS:
                bank[idx].append(patch_tokens(feats[idx], vit.num_prefix_tokens).cpu())
    for idx in CANDIDATE_LAYERS:
        bank[idx] = torch.cat(bank[idx], dim=0).to(device)
        print(f"  blocks.{idx}: bank {tuple(bank[idx].shape)}")

    queries = find_query_images()
    print(f"\n쿼리 이미지 {len(queries)}장 (TP/FP/TN)\n")

    results = []
    with torch.no_grad():
        for session, event, outcome, path in queries:
            pil_img = load_left_panel(path)
            x = to_tensor(pil_img, transform, device)
            vit.forward_features(x)
            for idx in CANDIDATE_LAYERS:
                q = patch_tokens(feats[idx], vit.num_prefix_tokens)
                d = torch.cdist(q, bank[idx])
                nn_dist, _ = d.min(dim=1)
                max_d = nn_dist.max().item()
                k = max(1, int(0.01 * nn_dist.numel()))
                top1pct = nn_dist.topk(k).values.mean().item()
                results.append((session, event, outcome, idx, max_d, top1pct))

    for h in handles:
        h.remove()

    print("=== 레이어별 TP/FP/TN 분리도 (max_dist 기준) ===")
    print(f"{'layer':>10} {'TP range':>16} {'FP range':>16} {'TN range':>16} {'margin(TPmin-FPmax)':>20}")
    for idx in CANDIDATE_LAYERS:
        groups = {"TP": [], "FP": [], "TN": []}
        for r in results:
            if r[3] == idx and r[2] in groups:
                groups[r[2]].append(r[4])  # max_d
        if not groups["TP"] or not groups["FP"]:
            continue
        tp_min, tp_max = min(groups["TP"]), max(groups["TP"])
        fp_min, fp_max = min(groups["FP"]), max(groups["FP"])
        tn_r = f"{min(groups['TN']):.2f}~{max(groups['TN']):.2f}" if groups["TN"] else "n/a"
        margin = tp_min - fp_max
        print(f"blocks.{idx:>2} {tp_min:6.2f}~{tp_max:<6.2f}   "
              f"{fp_min:6.2f}~{fp_max:<6.2f}   {tn_r:>16}   {margin:8.2f}"
              f"{'  <- FP/TP 완전분리' if margin > 0 else ''}")

    print("\n=== 레이어별 TP/FP/TN 분리도 (top1% 평균거리 = 이상 '영역 크기' 반영) ===")
    print(f"{'layer':>10} {'TP range':>16} {'FP range':>16} {'TN range':>16} {'margin(TPmin-FPmax)':>20}")
    for idx in CANDIDATE_LAYERS:
        groups = {"TP": [], "FP": [], "TN": []}
        for r in results:
            if r[3] == idx and r[2] in groups:
                groups[r[2]].append(r[5])  # top1pct
        if not groups["TP"] or not groups["FP"]:
            continue
        tp_min, tp_max = min(groups["TP"]), max(groups["TP"])
        fp_min, fp_max = min(groups["FP"]), max(groups["FP"])
        tn_r = f"{min(groups['TN']):.2f}~{max(groups['TN']):.2f}" if groups["TN"] else "n/a"
        margin = tp_min - fp_max
        print(f"blocks.{idx:>2} {tp_min:6.2f}~{tp_max:<6.2f}   "
              f"{fp_min:6.2f}~{fp_max:<6.2f}   {tn_r:>16}   {margin:8.2f}"
              f"{'  <- FP/TP 완전분리' if margin > 0 else ''}")

    for metric_i, metric_name in [(4, "max_dist"), (5, "top1pct")]:
        print(f"\n=== 개별 결과 상세 ({metric_name}) ===")
        print(f"{'session':>8} {'ev':>4} {'outcome':>7} | " + " | ".join(f"b{idx}" for idx in CANDIDATE_LAYERS))
        seen = set()
        for session, event, outcome, path in queries:
            key = (session, event, outcome)
            if key in seen or outcome not in ("TP", "FP"):
                continue
            seen.add(key)
            vals = [r[metric_i] for r in results if r[0] == session and r[1] == event and r[2] == outcome]
            print(f"{session:>8} {event:>4} {outcome:>7} | " + " | ".join(f"{v:5.2f}" for v in vals))


if __name__ == "__main__":
    main()
