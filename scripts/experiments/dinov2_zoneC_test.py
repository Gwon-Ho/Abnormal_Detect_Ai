"""DINOv2 실전 테스트: Zone C(배출측) crop 기준으로 정상/비정상 프레임의
feature 거리가 실제로 분리되는지 가볍게 확인 (PatchCore 학습 전 사전 점검).
"""
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import DATASET_ROOT, FRAMES_CSV

CSV_PATH = FRAMES_CSV
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
CROP_SIZE = 392  # 28 * 14 (dinov2 patch size)
ZONE_C = (0.55, 0.30, 0.85, 0.75)  # zone_config.yaml 기준 relative bbox
BANK_N = 500
TEST_NORMAL_N = 200
SEED = 42


def load_rows():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def crop_zone_c(img: Image.Image) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = ZONE_C
    return img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def embed_rows(rows, model, transform, device, batch_size=16):
    embs = []
    batch = []
    for r in rows:
        path = os.path.join(DATASET_ROOT, r["resized_path"])
        img = Image.open(path).convert("RGB")
        img = crop_zone_c(img)
        batch.append(transform(img))
        if len(batch) == batch_size:
            x = torch.stack(batch).to(device)
            with torch.no_grad():
                e = model(x)
            embs.append(e.cpu().numpy())
            batch = []
    if batch:
        x = torch.stack(batch).to(device)
        with torch.no_grad():
            e = model(x)
        embs.append(e.cpu().numpy())
    return np.concatenate(embs, axis=0)


def nn_cosine_dist(query_emb, bank_emb):
    bank_norm = bank_emb / np.linalg.norm(bank_emb, axis=1, keepdims=True)
    q_norm = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
    sims = q_norm @ bank_norm.T
    return 1 - sims.max(axis=1)


def main():
    random.seed(SEED)
    rows = load_rows()
    normal_rows = [r for r in rows if r["label"] == "normal"]
    abnormal_rows = [r for r in rows if r["label"] == "abnormal"]
    print(f"normal available: {len(normal_rows)}, abnormal available: {len(abnormal_rows)}")

    random.shuffle(normal_rows)
    bank_rows = normal_rows[:BANK_N]
    test_normal_rows = normal_rows[BANK_N:BANK_N + TEST_NORMAL_N]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = T.Compose([
        T.Resize((CROP_SIZE, CROP_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=cfg["mean"], std=cfg["std"]),
    ])

    print(f"embedding normal bank ({len(bank_rows)})...")
    bank_emb = embed_rows(bank_rows, model, transform, device)
    print(f"embedding normal test ({len(test_normal_rows)})...")
    test_normal_emb = embed_rows(test_normal_rows, model, transform, device)
    print(f"embedding abnormal ({len(abnormal_rows)})...")
    abnormal_emb = embed_rows(abnormal_rows, model, transform, device)

    normal_scores = nn_cosine_dist(test_normal_emb, bank_emb)
    abnormal_scores = nn_cosine_dist(abnormal_emb, bank_emb)

    print("\n=== 결과 (1 - cosine similarity to nearest normal bank sample) ===")
    print(f"normal_test : mean={normal_scores.mean():.4f} std={normal_scores.std():.4f} "
          f"min={normal_scores.min():.4f} max={normal_scores.max():.4f}")
    print(f"abnormal    : mean={abnormal_scores.mean():.4f} std={abnormal_scores.std():.4f} "
          f"min={abnormal_scores.min():.4f} max={abnormal_scores.max():.4f}")

    for pct in [90, 95, 99]:
        thresh = np.percentile(normal_scores, pct)
        tpr = (abnormal_scores > thresh).mean()
        fpr = (normal_scores > thresh).mean()
        print(f"threshold(normal_test {pct}th pct)={thresh:.4f} -> "
              f"TPR(abnormal 검출)={tpr:.1%}  FPR(정상 오탐)={fpr:.1%}")

    out_path = os.path.join(DATASET_ROOT, "metadata", "dinov2_zoneC_scores.npz")
    np.savez(out_path,
             bank_emb=bank_emb, test_normal_emb=test_normal_emb, abnormal_emb=abnormal_emb,
             normal_scores=normal_scores, abnormal_scores=abnormal_scores)
    print(f"\nsaved: {out_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        plt.hist(normal_scores, bins=40, alpha=0.6, label=f"normal_test (n={len(normal_scores)})", color="tab:blue")
        plt.hist(abnormal_scores, bins=40, alpha=0.6, label=f"abnormal (n={len(abnormal_scores)})", color="tab:red")
        plt.xlabel("anomaly score (1 - cosine sim to nearest normal bank)")
        plt.ylabel("count")
        plt.title("DINOv2 Zone-C embedding: normal vs abnormal separation")
        plt.legend()
        fig_path = os.path.join(DATASET_ROOT, "metadata", "dinov2_zoneC_histogram.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        print(f"saved histogram: {fig_path}")
    except Exception as e:
        print(f"histogram skipped: {e}")


if __name__ == "__main__":
    main()
