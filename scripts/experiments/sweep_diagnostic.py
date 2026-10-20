"""판별 진단 스윕 — 캐시된 임베딩으로 정규화 C·이벤트당 장수를 바꿔가며 held-out 분리 측정.

캐시(cache_embeddings.py 산출)만 있으면 몇 초. 어떤 설정에서도 분리가 안 살아나면 데이터 문제 확정.

사용법: python scripts/experiments/sweep_diagnostic.py [img_size]  (기본 518, results/emb_cache_<img>.npz 읽음)
"""
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import RESULTS_ROOT
from sklearn.linear_model import LogisticRegression

IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 518


def subsample_per_event(evtr, k, seed=0):
    """이벤트키별로 최대 k장의 인덱스만 남긴다(중복 near-duplicate 축소)."""
    rng = np.random.default_rng(seed)
    keep = []
    for ev in np.unique(evtr):
        idx = np.where(evtr == ev)[0]
        rng.shuffle(idx)
        keep.extend(idx[:k])
    return np.array(sorted(keep))


def separation(clf, Xho, ho_event, ho_gt):
    """held-out 이벤트별 persistence(방해확률≥0.5 비율)·max → 분리폭."""
    prob = clf.predict_proba(Xho)[:, 1]
    rows = []
    for ev in np.unique(ho_event):
        m = ho_event == ev
        gt = ho_gt[m][0]
        rows.append((gt, float((prob[m] >= 0.5).mean()), float(prob[m].max())))
    res = {}
    for j, name in [(1, "persist"), (2, "max")]:
        pos = [r[j] for r in rows if r[0] == "이상"]
        neg = [r[j] for r in rows if r[0] == "정상"]
        res[name] = (min(pos), max(neg), min(pos) - max(neg))
    return res


def main():
    d = np.load(str(RESULTS_ROOT / f"emb_cache_{IMG}.npz"), allow_pickle=True)
    Xtr, ytr, evtr = d["Xtr"], d["ytr"], d["evtr"]
    Xho, ho_event, ho_gt = d["Xho"], d["ho_event"], d["ho_gt"]
    print(f"IMG={IMG}  학습 {len(Xtr)} (이상 {int(ytr.sum())}), held-out 이벤트 {len(np.unique(ho_event))}\n")

    print(f"{'이벤트당':>7} {'C':>6} | {'persist 분리폭':>14} {'max 분리폭':>12}  판정")
    print("-" * 62)
    for k in [1, 5, 20]:
        idx = subsample_per_event(evtr, k)
        Xk, yk = Xtr[idx], ytr[idx]
        for C in [0.01, 0.1, 1.0]:
            clf = LogisticRegression(class_weight="balanced", max_iter=3000, C=C).fit(Xk, yk)
            r = separation(clf, Xho, ho_event, ho_gt)
            pg, mg = r["persist"][2], r["max"][2]
            ok = "분리 O" if (pg > 0 or mg > 0) else "겹침 X"
            print(f"{k:>7} {C:>6} | {pg:>+14.3f} {mg:>+12.3f}  {ok}")
    print("\n분리폭(+)이면 그 지표로 완전분리 가능. 전부 (-)면 튜닝 아닌 데이터 문제.")


if __name__ == "__main__":
    main()
