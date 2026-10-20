"""절단완료 자동 라벨링 GUI (PyQt5).

흐름:
  [자동 라벨링] 영상 선택 → "라벨링 중..." → 완료 팝업 → 예: 결과 재생(16배속, 라벨지점 1배속 3초)
  [라벨링 확인] 영상 선택 → 해당 CSV 있으면 재생, 없으면 "자동 라벨링을 진행해 주세요" 팝업

자동 라벨링 코어는 auto_label.py를 재사용(규칙기반, 학습 아님). 무거운 신호계산은 워커 스레드에서
수행해 GUI가 멈추지 않는다.

실행: conda activate ai 후  python scripts/autolabel_gui.py
"""
import csv
import os
import sys

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QDialog, QFileDialog, QHBoxLayout,
                             QLabel, QMessageBox, QProgressDialog, QPushButton,
                             QSlider, QVBoxLayout, QWidget)

import auto_label as AL
from config import LABELS_DIR, PROJECT_ROOT
from zone_utils import load_zone_rotated

GUI_STRIDE = 2          # 큰 원본 가속용 표본화(아크블록은 초 단위라 정밀도 충분)
SLOW_LEAD = 2.0         # 라벨 앞 2초를 1배속으로(로봇 복귀 과정을 봄)
SLOW_TAIL = 1.2         # 라벨 뒤 1.2초 더 1배속
FAST_STEP = 16          # 비이벤트 구간 배속
DEFAULT_OFFSET = 3.7    # 자동라벨 기본 오프셋(아크소멸→로봇원점 도착)
DISPLAY_W = 960


def csv_path_for(video_path):
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return str(LABELS_DIR / f"cut_events_{stem}_auto.csv")


def load_times(csv_file, fps):
    """라벨 시각(초) 목록. frame_idx(정수)를 우선 사용 — Excel로 고친 CSV는 timestamp_hms의
    '시(hour)'가 빠지지만(예: 01:10.6) 정수 컬럼은 그대로다(12_add_session_data.py와 같은 방식)."""
    times = []
    with open(csv_file, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if str(r.get("frame_idx") or "").strip():
                times.append(int(r["frame_idx"]) / fps)
            elif r.get("timestamp_hms"):
                times.append(AL.hms(r["timestamp_hms"]))
    return sorted(times)


# ----- 자동 라벨링 워커(스레드) --------------------------------------------
class LabelWorker(QThread):
    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path

    def run(self):
        try:
            zone_rot = load_zone_rotated(AL.TARGET_ZONE)
            res = AL.autolabel_core(self.video_path, zone_rot, manual_csv=None,
                                    stride=GUI_STRIDE,
                                    progress=lambda d, t: self.progress.emit(d, t))
            out_csv = csv_path_for(self.video_path)
            AL.write_csv(out_csv, res["cands"], res["real_fps"])
            out_png = str(PROJECT_ROOT / "logs" /
                          f"autolabel_review_{os.path.splitext(os.path.basename(self.video_path))[0]}.png")
            os.makedirs(os.path.dirname(out_png), exist_ok=True)
            AL.make_contact_sheet(self.video_path, res["cands"], res["real_fps"], zone_rot, out_png)
            self.finished_ok.emit({"csv": out_csv, "png": out_png,
                                   "n": len(res["cands"]), "merged": res["merged"]})
        except Exception as e:
            import traceback
            self.failed.emit(f"{e}\n{traceback.format_exc()}")


# ----- 클릭 위치로 바로 이동하는 탐색 바 -------------------------------------
class ClickableSlider(QSlider):
    """일반 비디오 플레이어처럼 클릭한 지점으로 즉시 점프하는 슬라이더."""

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.maximum() > self.minimum():
            frac = e.x() / max(1, self.width())
            val = self.minimum() + round(frac * (self.maximum() - self.minimum()))
            self.setValue(int(val))
            self.sliderMoved.emit(int(val))   # 사용자 이동으로 취급 → seek
            e.accept()
            return
        super().mousePressEvent(e)


# ----- 결과 재생 창 ----------------------------------------------------------
class PlaybackWindow(QDialog):
    def __init__(self, video_path, times, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"라벨 확인 - {os.path.basename(video_path)}")
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        # (구간시작, 구간끝, 라벨시각, 번호) — 라벨 앞은 감속만, 라벨시각부터 "CUT DONE" 표시
        self.zones = [(t - SLOW_LEAD, t + SLOW_TAIL, t, i + 1) for i, t in enumerate(times)]
        self.fi = 0
        self.ended = False
        self.paused = False

        self.video = QLabel(alignment=Qt.AlignCenter)
        self.video.setMinimumSize(DISPLAY_W, int(DISPLAY_W * 3 / 4))
        self.status = QLabel("재생 준비...")
        self.status.setFont(QFont("Consolas", 11))

        # 탐색 바(클릭·드래그로 이동) + 시각 표시
        seek_row = QHBoxLayout()
        self.slider = ClickableSlider(Qt.Horizontal)
        self.slider.setRange(0, max(0, self.total - 1))
        self.slider.sliderPressed.connect(self._on_seek_start)
        self.slider.sliderMoved.connect(self._on_seek)     # 사용자 이동(클릭/드래그)만 발생
        self.time_lbl = QLabel("00:00:00")
        self.time_lbl.setFont(QFont("Consolas", 10))
        seek_row.addWidget(self.slider); seek_row.addWidget(self.time_lbl)

        btns = QHBoxLayout()
        self.pause_btn = QPushButton("일시정지")
        close_btn = QPushButton("닫기")
        self.pause_btn.clicked.connect(self.toggle_pause)
        close_btn.clicked.connect(self.close)
        btns.addWidget(self.pause_btn); btns.addWidget(close_btn)

        lay = QVBoxLayout(self)
        lay.addWidget(self.video); lay.addWidget(self.status)
        lay.addLayout(seek_row); lay.addLayout(btns)

        self.total_hms = AL.sec_to_hms(self.total / self.fps) if self.total else "?"
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(max(15, int(1000 / self.fps)))

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.setText("재생" if self.paused else "일시정지")

    def _on_seek_start(self):
        self.paused = True
        self.pause_btn.setText("재생")

    def _on_seek(self, val):
        """사용자가 탐색 바를 움직인 위치로 이동(seek). 그 프레임을 정지 상태로 표시."""
        self.paused = True
        self.pause_btn.setText("재생")
        self.ended = False
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(val))
        self.fi = int(val)
        ok, frame = self.cap.read()
        if ok:
            shown = self.fi
            self.fi += 1
            self.render(shown, frame)

    def active_zone(self, t):
        """현재 시각이 속한 (라벨시각, 번호) 반환, 없으면 None."""
        for a, b, lt, idx in self.zones:
            if a <= t <= b:
                return lt, idx
        return None

    def next_step(self, t):
        if self.active_zone(t) is not None:
            return 1
        nexts = [a for a, _, _, _ in self.zones if a > t]
        if nexts:                          # 다음 라벨을 건너뛰지 않게 근처에선 감속
            return max(1, min(FAST_STEP, int((min(nexts) - t) * self.fps)))
        return FAST_STEP

    def tick(self):
        if self.paused or self.ended:
            return
        t = self.fi / self.fps
        step = self.next_step(t)
        for _ in range(step - 1):
            if not self.cap.grab():
                return self.finish()
            self.fi += 1
        shown = self.fi
        ok, frame = self.cap.read()
        if not ok:
            return self.finish()
        self.fi += 1
        self.render(shown, frame)

    def render(self, shown_idx, frame):
        """한 프레임을 오버레이(라벨 표시)와 함께 그리고, 상태·탐색바를 갱신."""
        t = shown_idx / self.fps
        zone = self.active_zone(t)
        if zone is None:
            speed = f"{FAST_STEP}x  빨리감기" if not self.paused else "정지"
        else:
            label_t, idx = zone
            h, w = frame.shape[:2]
            if t + 1e-6 >= label_t:
                cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 220, 220), 8)
                cv2.putText(frame, f"CUT DONE #{idx}  <- LABEL", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 220), 3, cv2.LINE_AA)
                speed = f">>> 절단완료 라벨 #{idx}"
            else:
                cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (120, 120, 120), 3)
                cv2.putText(frame, f"approaching #{idx}... ({label_t - t:.1f}s)", (20, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
                speed = f"라벨 #{idx} 접근중"
        self.show_frame(frame)
        self.status.setText(f"t={AL.sec_to_hms(t)}  {speed}   ({len(self.zones)}개 라벨)")
        self.time_lbl.setText(f"{AL.sec_to_hms(t)} / {self.total_hms}")
        self.slider.blockSignals(True)     # 프로그램 갱신이 seek을 유발하지 않도록
        self.slider.setValue(min(shown_idx, self.slider.maximum()))
        self.slider.blockSignals(False)

    def show_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        scale = DISPLAY_W / w
        disp = cv2.resize(frame_bgr, (DISPLAY_W, int(h * scale)))
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(img))

    def finish(self):
        self.ended = True
        self.status.setText("재생 완료. 탐색 바로 되돌아가 확인하거나 닫기를 누르세요.")

    def closeEvent(self, e):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        super().closeEvent(e)


# ----- 메인 창 ---------------------------------------------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("절단완료 자동 라벨링")
        self.resize(440, 230)
        title = QLabel("절단완료 자동 라벨링")
        title.setFont(QFont("맑은 고딕", 15, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)

        run_btn = QPushButton("자동 라벨링")
        review_btn = QPushButton("라벨링 확인")
        for b in (run_btn, review_btn):
            b.setMinimumHeight(48); b.setFont(QFont("맑은 고딕", 12))
        run_btn.clicked.connect(self.run_autolabel)
        review_btn.clicked.connect(self.review_existing)
        lay = QVBoxLayout(self)
        lay.addWidget(title); lay.addSpacing(10)
        lay.addWidget(run_btn); lay.addWidget(review_btn)
        self.worker = None

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "영상 선택", str(PROJECT_ROOT / "test_video"),
            "영상 (*.mp4 *.avi *.mkv *.mov);;모든 파일 (*.*)")
        return path

    def run_autolabel(self):
        video = self.pick_video()
        if not video:
            return
        self.progress = QProgressDialog("라벨링 중입니다...", None, 0, 100, self)
        self.progress.setWindowTitle("자동 라벨링")
        self.progress.setWindowModality(Qt.WindowModal)
        self.progress.setCancelButton(None)
        self.progress.setMinimumDuration(0)
        self.progress.setValue(0)
        self.progress.show()

        self.worker = LabelWorker(video)
        self.worker.progress.connect(
            lambda d, t: self.progress.setValue(int(d * 100 / max(1, t))))
        self.worker.finished_ok.connect(lambda info: self.on_labeled(video, info))
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_failed(self, msg):
        self.progress.close()
        QMessageBox.critical(self, "오류", f"자동 라벨링 실패:\n{msg}")

    def on_labeled(self, video, info):
        self.progress.setValue(100)
        self.progress.close()
        ans = QMessageBox.question(
            self, "완료",
            f"라벨링이 종료되었습니다. 검출 {info['n']}개"
            f" (같은 형상 중간 면 {info['merged']}개 제외).\n"
            f"결과를 확인하시겠습니까?",
            QMessageBox.Yes | QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.play(video, info["csv"])

    def review_existing(self):
        video = self.pick_video()
        if not video:
            return
        csv_file = csv_path_for(video)
        if not os.path.exists(csv_file):
            QMessageBox.information(
                self, "라벨 없음",
                "아직 라벨링 데이터가 없습니다.\n자동 라벨링을 진행해 주세요.")
            return
        self.play(video, csv_file)

    def play(self, video, csv_file):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        times = load_times(csv_file, fps)
        if not times:
            QMessageBox.information(self, "라벨 없음", "CSV에 라벨이 없습니다.")
            return
        dlg = PlaybackWindow(video, times, self)
        dlg.resize(DISPLAY_W + 40, int(DISPLAY_W * 3 / 4) + 120)
        dlg.exec_()


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
