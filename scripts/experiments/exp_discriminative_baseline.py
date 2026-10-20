"""[실험] 판별 분류 베이스라인 — DINOv2 특징 + 로지스틱 회귀 (정상 vs 방해).

PatchCore(정상 암기) 대신 '방해 신호를 직접 학습'하는 판별 방식의 첫 베이스라인.
동결 DINOv2 CLS 임베딩 → 클래스가중 로지스틱 회귀. held-out(video2/3)에서 이벤트 단위로
평가하고 PatchCore와 분리를 비교한다.

사용법: python scripts/experiments/exp_discriminative_baseline.py [img_size]  (기본 518)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torchvision.transforms.v2 as T
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import CUT_EVENTS, POST_FRAMES, VIDEOS, zone_crop_dir
from sklearn.linear_model import LogisticRegression
from zone_utils import crop_zone, load_zone_rotated

TARGET_ZONE = "BC_detect"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
device = "cuda" if torch.cuda.is_available() else "cpu"
IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 518


def hms(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


_tf = T.Compose([T.ToDtype(torch.float32, scale=True),
                 T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def load_backbone():
    m = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="token")
    return m.to(device).eval()


@torch.no_grad()
def embed(model, crops_bgr):
    """BGR crop 리스트 → CLS 임베딩 (N,384). 배치 처리."""
    out = []
    for i in range(0, len(crops_bgr), 32):
        batch = []
        for c in crops_bgr[i:i + 32]:
            rgb = cv2.cvtColor(cv2.resize(c, (IMG, IMG)), cv2.COLOR_BGR2RGB)
            batch.append(_tf(torch.from_numpy(rgb).permute(2, 0, 1)))
        x = torch.stack(batch).to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def load_folder(model, folder):
    paths = sorted(folder.iterdir())
    crops = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in paths]
    return embed(model, crops)


def eval_events(model, clf, zone_rot):
    """held-out 이벤트별: 20프레임 각각 방해확률 → persistence(≥0.5 비율)·max."""
    rows = []
    for session in ["video2", "video3"]:
        truth = TRUTH[session]
        events = []
        import csv
        with open(CUT_EVENTS[session], encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("event_id"):
                    events.append((r["event_id"], hms(r["timestamp_hms"])))
        events.sort(key=lambda e: e[1])
        cap = cv2.VideoCapture(str(VIDEOS[session]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        maxend = int(round(events[-1][1] * fps)) + POST_FRAMES + 2
        ei, active, crops, end, fi = 0, None, [], 0, 0
        while fi <= maxend:
            ok, frame = cap.read()
            if not ok:
                break
            if active is None and ei < len(events) and fi >= round(events[ei][1] * fps):
                active, crops = events[ei], []
                end = round(events[ei][1] * fps) + POST_FRAMES
            if active is not None:
                if fi < end:
                    crops.append(crop_zone(frame, TARGET_ZONE, rotated=zone_rot))
                else:
                    prob = clf.predict_proba(embed(model, crops))[:, 1]
                    rows.append({"s": session[-1], "ev": active[0],
                                 "gt": "이상" if active[0] in truth else "정상",
                                 "persist": float((prob >= 0.5).mean()), "max": float(prob.max())})
                    ei += 1; active = None
            fi += 1
        cap.release()
    return rows


def main():
    print(f"IMG_SIZE={IMG}, backbone={BACKBONE}")
    model = load_backbone()
    zone_rot = load_zone_rotated(TARGET_ZONE)

    root = zone_crop_dir(TARGET_ZONE)
    print("정상 임베딩...", flush=True)
    Xn = load_folder(model, root / "normal")
    print("이상 임베딩...", flush=True)
    Xa = load_folder(model, root / "abnormal")
    print(f"정상 {len(Xn)}장, 이상 {len(Xa)}장")

    X = np.concatenate([Xn, Xa])
    y = np.concatenate([np.zeros(len(Xn)), np.ones(len(Xa))])
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(X, y)
    print(f"학습 정확도(train): {clf.score(X, y):.3f}")

    print("\nheld-out 평가...", flush=True)
    rows = eval_events(model, clf, zone_rot)
    print(f"\n{'이벤트':>10} {'정답':>4} {'persist':>8} {'max':>7}")
    for r in sorted(rows, key=lambda r: (r["gt"], -r["persist"])):
        mark = " <<<" if r["gt"] == "이상" else ""
        print(f"  v{r['s']} ev{r['ev']:>3} {r['gt']:>4} {r['persist']:8.2f} {r['max']:7.3f}{mark}")
    for key in ["persist", "max"]:
        pos = [r[key] for r in rows if r["gt"] == "이상"]
        neg = [r[key] for r in rows if r["gt"] == "정상"]
        gap = min(pos) - max(neg)
        print(f"\n[{key}] 이상최소={min(pos):.3f} 정상최대={max(neg):.3f} "
              f"분리폭={gap:+.3f} {'완전분리 O' if gap > 0 else '겹침 X'}")


if __name__ == "__main__":
    main()
