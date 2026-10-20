"""판별 진단용 DINOv2 임베딩 캐시 생성 (한 번만, 느린 부분).

학습 크롭(정상/이상) + held-out(video2/3) 이벤트 프레임의 CLS 임베딩을 npz로 저장.
이후 sweep_diagnostic.py가 이 캐시로 C·이벤트당장수를 몇 초 만에 스윕한다.

사용법: python scripts/experiments/cache_embeddings.py [img_size]  (기본 518) -> results/emb_cache_<img>.npz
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
from config import CUT_EVENTS, POST_FRAMES, RESULTS_ROOT, VIDEOS, zone_crop_dir
from zone_utils import crop_zone, load_zone_rotated

TARGET_ZONE = "BC_detect"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
TRUTH = {"video2": {"14", "17"}, "video3": {"4", "11"}}
device = "cuda" if torch.cuda.is_available() else "cpu"
IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 518
_tf = T.Compose([T.ToDtype(torch.float32, scale=True),
                 T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def hms(s):
    h, m, sec = s.strip().split(":"); return int(h) * 3600 + int(m) * 60 + float(sec)


@torch.no_grad()
def embed(model, crops):
    out = []
    for i in range(0, len(crops), 32):
        batch = [_tf(torch.from_numpy(cv2.cvtColor(cv2.resize(c, (IMG, IMG)),
                                                   cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
                 for c in crops[i:i + 32]]
        out.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def main():
    print(f"IMG_SIZE={IMG}", flush=True)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0,
                              global_pool="token").to(device).eval()
    zone_rot = load_zone_rotated(TARGET_ZONE)
    root = zone_crop_dir(TARGET_ZONE)

    # 학습 크롭 (파일명 {session}_event{id}_frame{n} -> 이벤트키로 그룹)
    Xtr, ytr, evtr = [], [], []
    for label, folder in [(0, root / "normal"), (1, root / "abnormal")]:
        paths = sorted(folder.iterdir())
        crops = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in paths]
        emb = embed(model, crops)
        Xtr.append(emb); ytr += [label] * len(emb)
        evtr += [p.name.split("_frame")[0] for p in paths]
        print(f"  {'이상' if label else '정상'} {len(emb)}장", flush=True)
    Xtr = np.concatenate(Xtr)

    # held-out 이벤트 프레임
    Xho, ho_event, ho_gt = [], [], []
    for session in ["video2", "video3"]:
        truth = TRUTH[session]
        events = []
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
                    emb = embed(model, crops)
                    Xho.append(emb)
                    key = f"{session}_{active[0]}"
                    ho_event += [key] * len(emb)
                    ho_gt += [("이상" if active[0] in truth else "정상")] * len(emb)
                    ei += 1; active = None
            fi += 1
        cap.release()
        print(f"  {session} 완료", flush=True)
    Xho = np.concatenate(Xho)

    out = RESULTS_ROOT / f"emb_cache_{IMG}.npz"
    np.savez(str(out), Xtr=Xtr, ytr=np.array(ytr), evtr=np.array(evtr),
             Xho=Xho, ho_event=np.array(ho_event), ho_gt=np.array(ho_gt))
    print(f"\n저장: {out}  (학습 {len(Xtr)}, held-out {len(Xho)})")


if __name__ == "__main__":
    main()
