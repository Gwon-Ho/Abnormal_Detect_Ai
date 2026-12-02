"""절단 완료 이미지 검토 도구 (PyQt5). label_cctv.py가 뽑은 완료 프레임을 보고 정상/이상/폐기를 표시한다.

화면에 여러 장(기본 4×3)을 띄우고, 처음엔 모두 '정상'이다. 이상·폐기인 것만 클릭해 바꾸고 다음 쪽으로 넘긴다.
  왼쪽 클릭        정상 → 이상 → 폐기 → 정상 (테두리 초록/빨강/회색)
                   '이상'이 되는 순간 위치 표시 창이 열린다(드래그=박스, 클릭=점, 여러 개 가능)
                     Enter/Space 확정 · Backspace 마지막 표시 지우기 · Esc 취소
  오른쪽 클릭      크게 보기 (이상인 장면은 위치를 다시 고칠 수 있음)
  Space / →        다음 쪽 (이 쪽을 '검토함'으로 저장)
  ←                이전 쪽
  Z                BC 영역 확대 보기 ↔ 전체 화면 보기
결과는 <라벨링 폴더>/검토결과.csv에 쪽을 넘길 때마다 저장되고, 다시 열면 검토 안 한 곳부터 이어진다.
위치는 원본 화면 기준 비율 좌표 'x0,y0,x1,y1'(0~1, 점은 x0=x1)를 ';'로 이어 '위치' 열에 넣는다.
zone이 아니라 원본 화면 좌표라, 나중에 구역 경계를 다시 그려도 그대로 쓸 수 있다(2026-11-30 결정:
절단 구역 전체를 하나로 학습하고 이상 픽셀 위치로 투입/절단/배출을 판정).
목록은 _label_cache.json에서 읽으므로 라벨링이 도는 중에도 끝난 영상부터 검토할 수 있다.

실행: python scripts/review_frames.py "<영상 폴더>\\라벨링" [--cols 4 --rows 3]
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QRect, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QDialog, QGridLayout, QLabel, QMainWindow, QMessageBox,
                             QVBoxLayout, QWidget)

from zone_utils import crop_zone, load_zone_rotated

STATES = ["정상", "이상", "폐기"]
COLORS = {"정상": "#2e9e44", "이상": "#e03131", "폐기": "#868e96"}
RESULT_NAME = "검토결과.csv"
TILE_W = 440


def to_pixmap(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy())


def boxes_to_str(boxes):
    return ";".join(",".join(f"{v:.4f}" for v in b) for b in boxes)


def str_to_boxes(s):
    out = []
    for part in (s or "").split(";"):
        vals = part.split(",")
        if len(vals) == 4:
            out.append(tuple(float(v) for v in vals))
    return out


class MarkCanvas(QLabel):
    """원본 화면 위에서 이상 위치를 표시하는 캔버스. 드래그=박스, 짧은 클릭=점. 좌표는 0~1 비율."""

    def __init__(self, pixmap, boxes):
        super().__init__()
        self.base = pixmap
        self.boxes = list(boxes)
        self.drag = None
        self.setFixedSize(pixmap.size())
        self.redraw()

    def rel(self, p):
        return (min(max(p.x() / self.base.width(), 0.0), 1.0), min(max(p.y() / self.base.height(), 0.0), 1.0))

    def redraw(self, extra=None):
        pm = self.base.copy()
        qp = QPainter(pm)
        qp.setPen(QPen(QColor(255, 40, 40), 3))
        w, h = pm.width(), pm.height()
        for x0, y0, x1, y1 in self.boxes + ([extra] if extra else []):
            if abs(x1 - x0) < 1e-6 and abs(y1 - y0) < 1e-6:
                qp.drawEllipse(QPoint(int(x0 * w), int(y0 * h)), 12, 12)
            else:
                qp.drawRect(QRect(QPoint(int(min(x0, x1) * w), int(min(y0, y1) * h)),
                                  QPoint(int(max(x0, x1) * w), int(max(y0, y1) * h))))
        qp.end()
        self.setPixmap(pm)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag = self.rel(e.pos())

    def mouseMoveEvent(self, e):
        if self.drag:
            self.redraw((*self.drag, *self.rel(e.pos())))

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not self.drag:
            return
        x0, y0 = self.drag
        x1, y1 = self.rel(e.pos())
        if abs(x1 - x0) * self.base.width() < 6 and abs(y1 - y0) * self.base.height() < 6:
            box = (x0, y0, x0, y0)                                 # 거의 안 움직였으면 점
        else:
            box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.boxes.append(box)
        self.drag = None
        self.redraw()


class MarkDialog(QDialog):
    """원본 화면을 크게 띄우고 이상 위치를 표시한다. Enter/Space 확정, Backspace 지우기, Esc 취소."""

    def __init__(self, parent, title, img_bgr, boxes, editable):
        super().__init__(parent)
        self.setWindowTitle(title)
        scr = QApplication.primaryScreen().availableGeometry()
        pm = to_pixmap(img_bgr).scaled(int(scr.width() * 0.9), int(scr.height() * 0.82), Qt.KeepAspectRatio,
                                       Qt.SmoothTransformation)
        self.canvas = MarkCanvas(pm, boxes)
        self.canvas.setEnabled(editable)
        lay = QVBoxLayout(self)
        lay.addWidget(self.canvas)
        tip = ("이상 위치: 드래그=박스, 클릭=점 (여러 개 가능)   Enter/Space 확정 · Backspace 마지막 지우기 · Esc 취소"
               if editable else "보기 전용   Esc/Enter 닫기")
        lab = QLabel(tip)
        lab.setFont(QFont("맑은 고딕", 11))
        lay.addWidget(lab)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.accept()
        elif e.key() == Qt.Key_Backspace and self.canvas.boxes:
            self.canvas.boxes.pop()
            self.canvas.redraw()
        elif e.key() == Qt.Key_Escape:
            self.reject()


def load_items(label_dir):
    """처리 기록에서 이미지가 있는 이벤트 목록(영상·이벤트 순)."""
    cache_path = label_dir / "_label_cache.json"
    for _ in range(5):                                   # 라벨링이 동시에 쓰는 중이면 잠시 뒤 다시
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            break
        except (json.JSONDecodeError, OSError):
            time.sleep(0.5)
    else:
        raise RuntimeError(f"처리 기록을 읽을 수 없음: {cache_path}")
    items = []
    for key in sorted(cache):
        for ev in cache[key]["events"]:
            if ev.get("image"):
                items.append({"영상": key, "event_id": ev["event_id"], "image": ev["image"],
                              "arc_dur_s": ev["arc_dur_s"], "method": ev["method"], "t_s": ev["t_s"]})
    return items


class Tile(QLabel):
    def __init__(self, owner, idx):
        super().__init__(alignment=Qt.AlignCenter)
        self.owner, self.idx = owner, idx
        self.setFixedWidth(TILE_W + 12)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.owner.cycle(self.idx)
        elif e.button() == Qt.RightButton:
            self.owner.show_large(self.idx)


class Reviewer(QMainWindow):
    def __init__(self, label_dir, cols, rows):
        super().__init__()
        self.dir, self.cols, self.rows = label_dir, cols, rows
        self.per_page = cols * rows
        self.zone_rot = load_zone_rotated("BC_detect")
        self.crop_mode = True
        self.items = load_items(label_dir)
        self.result_path = label_dir / RESULT_NAME
        self.results = {}                                 # image -> {판정, 검토시각}
        if self.result_path.exists():
            with open(self.result_path, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    self.results[r["image"]] = r
        self.pool = ThreadPoolExecutor(max_workers=6)
        self.cache = {}                                   # (image, crop_mode) -> ndarray
        first = next((i for i, it in enumerate(self.items) if it["image"] not in self.results), 0)
        self.page = first // self.per_page
        self.pending = {}                                 # 이 쪽에서 바꾼 판정(넘길 때 저장)
        self.pending_loc = {}                             # 이 쪽에서 바꾼 이상 위치 image -> [box]

        self.setWindowTitle("절단 완료 이미지 검토")
        central = QWidget()
        lay = QVBoxLayout(central)
        self.info = QLabel()
        self.info.setFont(QFont("맑은 고딕", 11))
        lay.addWidget(self.info)
        grid = QGridLayout()
        self.tiles = [Tile(self, i) for i in range(self.per_page)]
        for i, t in enumerate(self.tiles):
            grid.addWidget(t, i // cols, i % cols)
        lay.addLayout(grid)
        help_ = QLabel("왼쪽 클릭: 정상→이상(위치 표시)→폐기   오른쪽 클릭: 크게 보기·위치 고치기   "
                       "Space/→: 다음 쪽(저장)   ←: 이전 쪽   Z: BC 확대/전체 화면")
        help_.setFont(QFont("맑은 고딕", 10))
        lay.addWidget(help_)
        self.setCentralWidget(central)
        self.render()

    # ----- 데이터 -----
    def page_items(self):
        s = self.page * self.per_page
        return self.items[s:s + self.per_page]

    def state(self, it):
        if it["image"] in self.pending:
            return self.pending[it["image"]]
        return self.results.get(it["image"], {}).get("판정", "정상")

    def locs(self, it):
        if it["image"] in self.pending_loc:
            return self.pending_loc[it["image"]]
        return str_to_boxes(self.results.get(it["image"], {}).get("위치", ""))

    def load_img(self, rel, crop):
        img = cv2.imdecode(np.fromfile(str(self.dir / rel), np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if img is None:
            return np.zeros((240, 320, 3), np.uint8)
        if crop:
            img = crop_zone(img, "BC_detect", rotated=self.zone_rot)
        h, w = img.shape[:2]
        return cv2.resize(img, (TILE_W, int(h * TILE_W / w)), interpolation=cv2.INTER_AREA)

    def get(self, rel):
        key = (rel, self.crop_mode)
        if key not in self.cache:
            self.cache[key] = self.pool.submit(self.load_img, rel, self.crop_mode)
        return self.cache[key]

    def prefetch(self):
        s = (self.page + 1) * self.per_page
        for it in self.items[s:s + self.per_page]:
            self.get(it["image"])
        if len(self.cache) > self.per_page * 8:            # 메모리 관리
            keep = {(it["image"], self.crop_mode) for it in self.page_items()}
            for k in list(self.cache)[: len(self.cache) - self.per_page * 4]:
                if k not in keep:
                    self.cache.pop(k, None)

    # ----- 화면 -----
    def render(self):
        its = self.page_items()
        for i, t in enumerate(self.tiles):
            if i >= len(its):
                t.clear()
                t.setStyleSheet("")
                continue
            it = its[i]
            st = self.state(it)
            img = self.get(it["image"]).result().copy()
            name = Path(it["영상"]).stem[-10:]
            tag = f"{name} ev{it['event_id']}  arc{it['arc_dur_s']}s"
            cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
            cv2.putText(img, tag, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if st != "정상":                               # 한글은 OpenCV로 못 그려 영문 표기
                n_loc = len(self.locs(it)) if st == "이상" else 0
                label = (f"ABNORMAL ({n_loc} mark)" if n_loc else "ABNORMAL (no mark)") if st == "이상" else "DISCARD"
                cv2.putText(img, label, (8, img.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (49, 49, 224) if st == "이상" else (150, 150, 150),
                            2, cv2.LINE_AA)
            if st == "이상" and not self.crop_mode:        # 전체 화면 보기에선 표시한 위치도 그린다
                h, w = img.shape[:2]
                for x0, y0, x1, y1 in self.locs(it):
                    if x1 - x0 < 1e-6 and y1 - y0 < 1e-6:
                        cv2.circle(img, (int(x0 * w), int(y0 * h)), 6, (40, 40, 255), 2)
                    else:
                        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (40, 40, 255), 2)
            t.setPixmap(to_pixmap(img))
            t.setStyleSheet(f"border: 6px solid {COLORS[st]}; background: #111;")
            reviewed = it["image"] in self.results
            t.setToolTip(f"{it['영상']}  ev{it['event_id']}  t={it['t_s']:.1f}s  아크 {it['arc_dur_s']}s  "
                         f"{it['method']}  {'(검토함)' if reviewed else ''}")
        n_rev = len(self.results)
        n_abn = sum(1 for r in self.results.values() if r["판정"] == "이상")
        n_dis = sum(1 for r in self.results.values() if r["판정"] == "폐기")
        pages = max(1, (len(self.items) + self.per_page - 1) // self.per_page)
        first = its[0] if its else None
        where = f"{first['영상']}  ev{first['event_id']}~" if first else ""
        self.info.setText(f"쪽 {self.page + 1}/{pages}   검토 {n_rev}/{len(self.items)}장   이상 {n_abn}   폐기 {n_dis}"
                          f"   |  {where}   [{'BC 확대' if self.crop_mode else '전체 화면'}]")
        self.prefetch()

    def cycle(self, idx):
        its = self.page_items()
        if idx >= len(its):
            return
        it = its[idx]
        new = STATES[(STATES.index(self.state(it)) + 1) % len(STATES)]
        self.pending[it["image"]] = new
        if new == "이상":
            self.mark(it)                                  # 이상이 되는 순간 위치 표시
        else:
            self.pending_loc[it["image"]] = []             # 이상이 아니면 위치는 없앤다
        self.render()

    def mark(self, it, editable=True):
        img = cv2.imdecode(np.fromfile(str(self.dir / it["image"]), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        dlg = MarkDialog(self, f"{it['영상']}  ev{it['event_id']}  ({self.state(it)})", img, self.locs(it), editable)
        if dlg.exec_() == QDialog.Accepted and editable:
            self.pending_loc[it["image"]] = list(dlg.canvas.boxes)

    def show_large(self, idx):
        its = self.page_items()
        if idx >= len(its):
            return
        it = its[idx]
        self.mark(it, editable=self.state(it) == "이상")
        self.render()

    # ----- 저장·이동 -----
    def commit_page(self):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for it in self.page_items():
            st = self.state(it)
            self.results[it["image"]] = {"image": it["image"], "영상": it["영상"], "event_id": it["event_id"],
                                         "판정": st, "위치": boxes_to_str(self.locs(it)) if st == "이상" else "",
                                         "검토시각": now}
        self.pending.clear()
        self.pending_loc.clear()
        tmp = self.result_path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["image", "영상", "event_id", "판정", "위치", "검토시각"],
                               extrasaction="ignore", restval="")
            w.writeheader()
            w.writerows(self.results.values())
        tmp.replace(self.result_path)                      # 쓰는 도중 꺼져도 기존 결과가 깨지지 않게

    def next_page(self):
        self.commit_page()
        if (self.page + 1) * self.per_page >= len(self.items):
            n = len(self.items)
            self.items = load_items(self.dir)              # 라벨링이 새로 끝낸 영상이 있으면 이어서
            if len(self.items) == n:
                self.render()
                QMessageBox.information(self, "끝", "지금까지 라벨링된 이미지를 모두 검토했습니다.")
                return
        self.page += 1
        self.render()

    def prev_page(self):
        if self.pending or self.pending_loc:
            self.commit_page()
        if self.page > 0:
            self.page -= 1
            self.render()

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key_Space, Qt.Key_Right, Qt.Key_Return, Qt.Key_Enter):
            self.next_page()
        elif k == Qt.Key_Left:
            self.prev_page()
        elif k == Qt.Key_Z:
            self.crop_mode = not self.crop_mode
            self.render()

    def closeEvent(self, e):
        if self.pending or self.pending_loc:
            self.commit_page()
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=3)
    args = ap.parse_args()
    app = QApplication(sys.argv)
    w = Reviewer(Path(args.label_dir), args.cols, args.rows)
    w.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
