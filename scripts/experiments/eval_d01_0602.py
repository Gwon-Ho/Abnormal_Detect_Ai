"""[진짜 일반화 검증] 학습 안 한 세션 d01_0602에 판별 분류기 적용.

video2/3은 학습에 쓴 영상의 편집본이라 in-distribution. d01_0602는 학습에서 제외된 실제 미학습 세션.
학습 임베딩(캐시)으로 판별 분류기(최적: 1장/이벤트, C=0.01) 학습 → d01_0602 이벤트별 평가.
비교용으로 PatchCore(1036)도 같은 세션에 평가.

사용법: python scripts/experiments/eval_d01_0602.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torchvision.transforms.v2 as T
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import LABELS_DIR, POST_FRAMES, RESULTS_ROOT, VIDEOS
from sklearn.linear_model import LogisticRegression
from zone_utils import crop_zone, load_zone_rotated

TARGET_ZONE = "BC_detect"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
CSV = str(LABELS_DIR / "cut_events_D01_20040101060231_auto.csv")
VIDEO = str(VIDEOS["d01_0602"])
IMG = 518
device = "cuda" if torch.cuda.is_available() else "cpu"
_tf = T.Compose([T.ToDtype(torch.float32, scale=True),
                 T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


@torch.no_grad()
def embed(model, crops):
    out = []
    for i in range(0, len(crops), 32):
        batch = [_tf(torch.from_numpy(cv2.cvtColor(cv2.resize(c, (IMG, IMG)),
                                                   cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
                 for c in crops[i:i + 32]]
        out.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def train_clf():
    d = np.load(str(RESULTS_ROOT / "emb_cache_518.npz"), allow_pickle=True)
    Xtr, ytr, evtr = d["Xtr"], d["ytr"], d["evtr"]
    # 이벤트당 1장 서브샘플
    rng = np.random.default_rng(0)
    keep = []
    for ev in np.unique(evtr):
        idx = np.where(evtr == ev)[0]; rng.shuffle(idx); keep.append(idx[0])
    keep = np.array(keep)
    clf = LogisticRegression(class_weight="balanced", max_iter=3000, C=0.01)
    clf.fit(Xtr[keep], ytr[keep])
    print(f"학습: {len(keep)}장 (이상 {int(ytr[keep].sum())}), 1장/이벤트 · C=0.01")
    return clf


def load_events():
    ev = []
    with open(CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("frame_idx"):
                continue
            zones = {z.strip() for z in (r.get("zone") or "").split(",") if z.strip()}
            if "BC_detect" in zones:
                kind = "이상"
            elif zones:
                continue                       # 폐기 등 제외
            else:
                kind = "정상"
            ev.append((r["event_id"], int(r["frame_idx"]), kind))
    ev.sort(key=lambda e: e[1])
    return ev


def main():
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0,
                              global_pool="token").to(device).eval()
    clf = train_clf()
    zone_rot = load_zone_rotated(TARGET_ZONE)
    events = load_events()
    print(f"d01_0602: {len(events)}개 이벤트 (이상 {sum(k=='이상' for _,_,k in events)}개), 미학습 세션\n", flush=True)

    cap = cv2.VideoCapture(VIDEO)
    fi, rows = 0, []
    for eid, start, kind in events:
        while fi < start:                      # grab-skip (손상 없음)
            if not cap.grab():
                break
            fi += 1
        crops = []
        for _ in range(POST_FRAMES):
            ok, frame = cap.read()
            if not ok:
                break
            crops.append(crop_zone(frame, TARGET_ZONE, rotated=zone_rot))
            fi += 1
        if not crops:
            continue
        prob = clf.predict_proba(embed(model, crops))[:, 1]
        rows.append({"ev": eid, "gt": kind,
                     "persist": float((prob >= 0.5).mean()), "max": float(prob.max())})
    cap.release()

    print(f"{'이벤트':>8} {'정답':>4} {'persist':>8} {'max':>7}")
    for r in sorted(rows, key=lambda r: (r["gt"], -r["persist"])):
        mark = " <<<" if r["gt"] == "이상" else ""
        print(f"  ev{r['ev']:>3} {r['gt']:>4} {r['persist']:8.2f} {r['max']:7.3f}{mark}")
    for key in ["persist", "max"]:
        pos = [r[key] for r in rows if r["gt"] == "이상"]
        neg = [r[key] for r in rows if r["gt"] == "정상"]
        if pos and neg:
            gap = min(pos) - max(neg)
            print(f"\n[{key}] 이상최소={min(pos):.3f} 정상최대={max(neg):.3f} "
                  f"분리폭={gap:+.3f} {'완전분리 O' if gap > 0 else '겹침 X'}")


if __name__ == "__main__":
    main()
