# 돌발 상황 판단 AI — 2주 미니 프로젝트 Day별 실행 계획

> 원본: `돌발상황_AI_2주_미니프로젝트_계획.pptx`를 Day 단위 실행 체크리스트로 재정리
> 목표: 2주 후 보고 가능한 PoC 결과 확보 (모델 후보 확정 + 실증 프레임워크 구축)
> 제약: 정상 데이터 일부 확보 중 / 비정상 데이터 부족 / RTX5070 노트북 1대 / CUDA·conda 환경 준비 완료

| Day | 날짜(가정, 평일 기준) | 핵심 산출물 |
|---|---|---|
| 1 | 7/9 (목) | experiment_plan.md |
| 2 | 7/10 (금) | dataset 폴더 구조, metadata CSV 템플릿 |
| 3 | 7/13 (월) | zone_config.yaml, crop 샘플 |
| 4 | 7/14 (화) | PatchCore baseline 결과 |
| 5 | 7/15 (수) | 비교 모델(PaDiM/FastFlow) 결과 |
| 6 | 7/16 (목) | synthetic anomaly 반응성 기록 |
| 7 | 7/17 (금) | 1주차 중간 정리 |
| 8 | 7/20 (월) | PatchCore v1/v2 비교 |
| 9 | 7/21 (화) | 공정 유형별 모델 전략 결정 |
| 10 | 7/22 (수) | zone 기반 action rule |
| 11 | 7/23 (목) | inference pipeline + JSON 출력 |
| 12 | 7/24 (금) | 비정상 후보 로그 |
| 13 | 7/27 (월) | 최종 모델 선정 |
| 14 | 7/28 (화) | mini_project_report.md, 요약 PPT |

> 날짜는 평일 기준 가정치이며, 실제 진행 속도에 맞춰 조정 가능합니다.

---

## Week 1: Day 1–3 — 데이터·ROI 기반 구축

**목표**: 다음 주 정상 데이터 유입 즉시 학습 가능한 실험 구조를 먼저 완성

### Day 1 — 문제 정의·실험 구조 고정
- [ ] 공정 유형 정의: 중간가공 / 2컷가공 / 일반가공
- [ ] 우선순위 확정: 일반·2컷 가공 우선
- [ ] 모델 후보 확정: PatchCore + 비교 모델(PaDiM, FastFlow)
- [ ] Zone 정의: 유입측 / 중앙 / 배출측 / 클램프

**산출물**: `experiment_plan.md` (모델 후보·실험 범위·성공 기준 정리)

**진행 로그**
- [x] 2026-07-08: conda `ai` 환경 GPU 동작 확인 — `check_gpu.py` 작성·실행, RTX5070 CUDA 12.8 정상 인식
- [x] 2026-07-08: `anomalib 2.5.0` 설치 (PatchCore/PaDiM/FastFlow 포함), 기존 torch 2.11.0+cu128 유지 확인 — 모델 후보 실행 환경 준비 완료
- [ ] 공정 유형 정의·우선순위 확정·Zone 정의·`experiment_plan.md` 작성은 아직 미착수 (현장 데이터/의사결정 필요)

### Day 2 — 데이터 폴더링·프레임 추출
- [ ] CCTV/녹화 영상 frame 추출 스크립트 작성
- [ ] process_type별 정상 데이터 분류
- [ ] after-cut frame 중심 저장
- [ ] metadata CSV 템플릿 작성

**산출물**: `dataset/` 구조 (raw / processed / metadata 폴더 표준화)

**진행 로그**
- [x] 2026-07-09: 실제 영상 확보 — `D01_20040101011856.mp4` (1시간 15분 27초, 20fps, 2560x1920). 이상 구간 라벨 2건 수신: case1(01:05:32~01:05:49), case2(01:13:36~01:13:46), 나머지 전 구간 정상
- [x] `extract_frames.py` 작성·실행 — 정상 1fps 샘플링(이상구간 ±5초 버퍼 제외) + 이상구간 20fps 전체 추출, `dataset/frames/{normal,abnormal/case1,abnormal/case2}` + `dataset/metadata/frames.csv`
- ⚠️ **이슈 발견**: `cv2.CAP_PROP_POS_FRAMES` seek 방식이 이 HEVC 영상에서 프레임 손상 유발(B-frame 참조 유실, "Could not find ref with POC"). 순차 디코딩(`cap.read()` 반복)으로 전환해 해결 — 향후 이 영상(들)을 다룰 때 seek 대신 순차 디코딩 사용 필요
- [x] 추출 완료 (2026-07-09, 소요 29.2분): 정상 4,479장(7.3GB) / case1 341장 / case2 201장(합 906MB) — 원본 해상도(2560x1920) 그대로라 용량 큼, 학습 전 리사이즈 검토 필요
- [x] 리사이즈 완료: `resize_frames.py`로 절반 해상도(1280x960) 변환, `dataset/frames_resized/`에 저장(2.7GB, 원본은 보존). `frames.csv`에 `resized_path` 컬럼 추가
- [x] 2026-07-09: case1/case2 이상 유형 확정 — 둘 다 동일 상황(**잔재 미낙하/걸림, 배출측 = Zone C**). case1 내 작업자 개입 구간(078695~078780, 86프레임)은 순수 이상 상황이 아니므로 `label=excluded`로 분리. `update_metadata_labels.py`로 `frames.csv`에 `anomaly_type=remnant_stuck_outlet`, `zone=C_outlet`, `excluded`, `exclude_reason` 컬럼 추가
  - 최종 라벨 분포: normal 4,479 / abnormal 456 (case1 255 + case2 201) / excluded 86
- [ ] process_type별 정상 데이터 분류는 미착수 (공정 유형 정의 자체가 인수인계 확인 대기 중)

### Day 3 — ROI crop·zone crop 생성
- [ ] 전체 view에서 분석 ROI crop
- [ ] 유입측 / 중앙 / 배출측 crop 생성
- [ ] `zone_config.yaml` 작성
- [ ] crop 결과 육안 검토

**산출물**: `zone_config.yaml` (유입측·중앙·배출측 polygon 정의), crop 샘플 (ROI 품질·사각지대 확인)

**진행 로그**
- [x] 2026-07-09: `zone_config.yaml` v0.1 작성 — 상부 카메라 기준, Zone A(유입측)/B(중앙 절단부, dynamic ROI 제안)/C(배출측) 정의. 참고 이미지("배출부 잔재걸침 .png") 1장 기반 잠정 좌표
- [x] 2026-07-10: `scripts/08_define_zones.py`(cv2.selectROI 기반 GUI 도구) 제작 — 사용자가 참고 이미지 위에서 마우스로 A/B/C 영역 직접 지정, `zone_config.yaml` 자동 갱신
- [x] Zone C 재확인: 기존에 "어두운 캐비티"로 추정했던 게 오판이었고, **실제 배출측은 토치/절단 헤드 근처**로 확정 (status: CONFIRMED_MANUAL)
- [x] crop 스크립트가 `zone_config.yaml`을 직접 읽도록 `scripts/zone_utils.py` 추가 (좌표 하드코딩 동기화 문제 방지)
- [ ] Zone B dynamic 여부 최종 확정, 정상 상태 전체 화각 참고 이미지 추가 확보는 미착수

---

## Week 1: Day 4–7 — 모델 Baseline 및 1차 검증

**목표**: 정상 데이터 기반 anomaly map 생성 가능성과 synthetic 잔재 반응성 확인

### Day 4 — PatchCore baseline
- [ ] 정상 데이터만으로 학습
- [ ] 일반/2컷/통합 모델 비교
- [ ] 정상 score 분포 확인

**진행 로그**
- [x] 2026-07-10: PatchCore(DINOv2 vit_small backbone, Zone C crop) 1차 시도 — 정상 480장(공정 전체 무작위 샘플) 학습 → AUROC 0.528(거의 랜덤). 원인: 정상 세트에 로봇 작업/자재 이동 등 이질적 상태가 섞여 memory bank가 기준점 역할을 못 함
- [x] 사용자가 리뷰 갤러리(00:00~16:40 구간, 1fps)에서 "절단 완료 후 안정 상태" 151프레임 직접 라벨링
- [x] **재학습**: 안정 상태만 121장(train) + 비정상 456장 전체(val=test) → **AUROC 0.981, F1 0.998** — 정상 정의를 좁히는 게 데이터 양보다 훨씬 중요함을 확인
- [x] 2026-07-10: Zone C 좌표를 사용자 직접 확인값(토치 근처)으로 재크롭 후 재학습 → **AUROC 0.998, F1 0.998** — 이전보다 더 개선. 현재 최종 baseline (`results/Patchcore/hanwha_zoneC/latest`)
- [ ] 일반/2컷/통합 모델 비교, 전체 영상(1h15m)에 대한 안정 구간 라벨링 확장은 아직 미착수

### Day 5 — 비교 모델 학습
- [ ] PaDiM 또는 FastFlow 비교 학습
- [ ] 정상 오탐률·heatmap 품질 비교
- [ ] 추론 시간 측정

### Day 6 — Synthetic anomaly 검증
- [ ] metal patch / cutout / polygon 형태 잔재 합성 삽입
- [ ] zone별 반응성 확인
- [ ] 위치 판정 정확도 기록

### Day 7 — 1주차 중간 정리
- [ ] 정상 오탐 원인 정리
- [ ] 모델 후보 1차 판단
- [ ] 추가 데이터 요청 목록 작성

**Week 1 중간 보고 포인트**
- PatchCore가 정상 절단 완료 상태의 주요 시각 패턴을 학습하는지 확인
- 정상 이미지에서 반복적으로 높은 score가 발생하는 영역을 오탐 후보로 정리
- synthetic anomaly가 유입측/중앙/배출측 위치에 따라 anomaly map으로 분리되는지 확인
- 실제 성능으로 과장하지 않고 "위치 반응성 사전 검증"으로 보고

---

## Week 2: Day 8–10 — 데이터 확장·운영전략·Rule 설계

**목표**: 추가 정상 데이터를 반영하고 공정 유형별 모델/threshold 전략을 결정

### Day 8 — 추가 정상 데이터 반영
- [ ] 신규 정상 데이터 import
- [ ] process_type별 분류
- [ ] ROI crop 재생성
- [ ] PatchCore 재학습 및 v1/v2 비교

### Day 9 — 공정 유형별 모델 전략 결정
- [ ] 통합 모델 vs 공정별 모델 비교
- [ ] 일반+2컷 전용 threshold 검토
- [ ] middle process 후순위 전략 수립

**Day 9 핵심 결정 — 권장: Hybrid 전략**
- 일반 가공 + 2컷 가공은 별도 모델 또는 별도 threshold 적용
- 중간가공은 정상 baseline으로만 두고 후순위 적용

### Day 10 — Zone 기반 action rule 설계
- [ ] score / area / persistence 기준 설정
- [ ] zone별 대응 정의
- [ ] 재촬영 / 정지 / 작업자 확인 조건 분리

**Day 10 Rule 입력·출력**
- 입력: `process_type, zone, score, area, persistence, robot/clamp/conveyor state`
- 출력: `normal, recheck, alarm, stop, manual_check, auto_discharge_candidate`

---

## Week 2: Day 11–14 — 추론 파이프라인·후보 데이터·보고자료

**목표**: 시스템 반영 가능한 출력 형식과 최종 보고 패키지 완성

### Day 11 — Inference pipeline 구현
- [x] 이미지 → ROI crop → PatchCore 파이프라인 연결
- [ ] heatmap → blob → zone 매칭
- [ ] 결과 JSON 출력

**진행 로그**
- [x] 2026-07-10: `scripts/09_realtime_inference_demo.py` 작성 — 절단완료 타임스탬프(cut_events.csv) 기준으로 5초 윈도우(20/30fps 자동감지) 동안 Zone C crop → PatchCore 판정 → 라이브 오버레이 표시 → `results/inference_runs/<run_id>/{normal,abnormal}/` 저장 + `events.json` 요약. HEVC seek 손상 이슈 재확인(순차 디코딩만 사용), `torch.load` weights_only=True 기본값 이슈 회피(`weights_only=False`), Windows cp949 콘솔 문제 없음 확인
- [x] 사용자가 별도로 녹화한 검증 영상(`mode_test_video_30fps.mp4`, 1440x1080/H264/30fps, D01과 다른 세션·인코딩)으로 18개 절단완료 이벤트 전체 실행
- ⚠️ **중대 발견**: 18개 이벤트 **전부 ABNORMAL로 오판** (실제 이상은 event14, event17 단 2개). Zone C crop 위치는 육안 확인 결과 정확함 — 문제는 **학습 데이터가 D01 영상의 단일 16분 구간(121장)뿐**이라 다른 세션/인코딩(조명·색감·압축 차이)에 전혀 일반화가 안 됨. 즉 현재 모델은 "잔재걸림 판별기"가 아니라 "그 16분 구간과 다르면 전부 이상"에 가까움
- [x] **결론/다음 과제**: 여러 세션·시간대·조명 조건을 포괄하는 정상 데이터 대폭 확충 필요 (Day 8 "추가 정상 데이터 반영"과 직결). 현재 baseline(AUROC 0.998)은 동일 세션 내부 평가라서 과대평가된 수치였음 — 실제 배포 가능 여부는 이 일반화 문제 해결 후 재평가 필요
- [x] 2026-07-10: `scripts/10_add_video2_data.py`로 video2(mode_test_video_30fps) 데이터 병합 — 정상 16개 이벤트에서 1fps 샘플(80장), 이상 2개 이벤트(event14/17) 전체(300장) 추가. `frames_zoneC_stable/` 최종: 정상 231장(D01 151 + video2 80), 이상 756장(D01 456 + video2 300)
- [x] 결합 데이터로 재학습(v3) → **AUROC 0.939, F1 0.997** (v2 D01 단일세션 0.998 대비 하락했지만, 두 세션이 섞인 더 어려운 평가라 오히려 건전한 수치. 체크포인트 `results/Patchcore/hanwha_zoneC/latest`로 갱신)
- [x] v3 모델로 video2 18개 이벤트 재검증 → 개별 프레임 판정은 여전히 노이즈 있음(정상 이벤트도 최대 46.7% 프레임이 오탐) but **"5초 윈도우 중 이상 프레임 비율(persistence)"로 보면 완전히 분리됨**: 정상 16개 = 0~46.7%, 이상 2개(event14/17) = 둘 다 100%. 50% 임계값 하나로 **18/18 전부 정확 판정**
- [x] **Rule Engine 설계 검증**: 원래 문서(Day 10)의 "score뿐 아니라 persistence 기준 필요"가 실측으로 확인됨. `scripts/09_realtime_inference_demo.py`의 이벤트 판정 로직을 `abnormal_frame_count > 0`(단일 프레임)에서 `abnormal_fraction >= PERSISTENCE_THRESHOLD(0.5)`(지속성 기준)로 변경
- [x] 2026-07-10: 세 번째 영상(`model_test_video_30fps_2.mp4`, 완전 held-out, 15개 이벤트)으로 블라인드 검증 실행 → **정확도 12/15(80%), 재현율 1/2(50%) — 실제 이상 event4를 놓침(미탐), event1/7은 오탐**
- ⚠️ **persistence 50% 규칙이 held-out에서는 깨짐**: video2에서는 정상 최대 46.7% vs 이상 100%로 완전분리됐지만, video3에서는 정상 event1이 60.7%인데 실제 이상 event4는 29.3%뿐 — 겹침 발생. max_score도 겹침(event4 이상=12.27, event1 정상=12.32). 즉 video2의 "완벽한 분리"는 학습 데이터에 video2가 일부 섞여 들어간 효과였을 가능성이 큼
- [ ] **다음 과제(재확인)**: 미탐(false negative)이 더 심각한 문제 — 학습 정상 데이터를 세션 3개 이상으로 계속 확충 필요 (Day 8). persistence 임계값도 세션이 늘어난 뒤 재조정 필요. 지금 단계에서 실배포 판단은 시기상조

**Day 11 결과 JSON 예시**
```json
{
  "process_type": "general",
  "status": "abnormal_candidate",
  "zone": "outlet",
  "score": 0.82,
  "recommended_action": "stop_and_recheck"
}
```

### Day 12 — CCTV 후보 구간 검토
- [ ] 작업자 접근 / 설비 정지 구간 중심 검토
- [ ] 비정상 후보 frame 확보
- [ ] 후보 로그 작성

**Day 12 비정상 후보 확보 기준**
- 작업자가 설비 주변에 접근한 시점
- 공정이 멈춘 시점
- 컨베이어 역방향 구동 시점
- 절단 후 다음 공정까지 지연된 구간
- 비상정지·알람 시간대

### Day 13 — 최종 모델 선정
- [ ] PatchCore vs 비교 모델 정리
- [ ] threshold/오탐 경향 정리
- [ ] 시스템 반영 구조 확정

### Day 14 — 보고자료 작성
- [ ] `mini_project_report.md` 작성
- [ ] 요약 PPT 작성
- [ ] heatmap/JSON 샘플 첨부

---

## 실증 지표 (전체 기간 공통 추적)

- **정상 오탐률**: 정상 after-cut 이미지에서 이상 후보로 잘못 잡히는 비율
- **score 분포**: 중간가공 / 2컷 / 일반가공별 정상 anomaly score 변화
- **위치 반응성**: synthetic anomaly의 유입측·중앙·배출측 zone 매칭 성공 여부
- **추론 시간**: RTX5070 노트북에서 이미지 1장당 처리 시간
- **보고 가능성**: heatmap·bbox·JSON 출력이 작업자가 납득 가능한지

> 주의: 실제 비정상 검출률은 PLC 이벤트 기반 비정상 데이터 확보 후 별도 산정

---

## 2주 후 최종 보고 패키지 (Day 14 목표)

1. **모델 선정 결과**: PatchCore / PaDiM·FastFlow 비교, 정상 오탐률·heatmap 품질, 추론 속도 및 운영 난이도
2. **정상 데이터 분석**: 공정 유형별 score 분포, 일반/2컷 가공 우선 적용 근거, 오탐 후보 영역 정리
3. **위치 기반 실증**: synthetic anomaly 위치 반응성, zone 매칭 결과, 작업자 검토용 heatmap 샘플
4. **시스템 반영안**: PLC 절단 완료 trigger → ROI crop → PatchCore → Rule Engine, 알람/정지/재촬영부터 적용
5. **데이터 확보 계획**: PLC 비상정지 이벤트 연동, 전후 N초 CCTV 자동 저장, abnormal_candidate DB 구축
6. **다음 단계**: 공정별 threshold 보정, 비정상 데이터 기반 검증, 제한 조건 자동 복구 확대

**최종 보고 문장**: "잔재 이상 판단의 1차 모델은 PatchCore 기반 anomaly detection으로 선정하고, zone 기반 Rule Engine을 통해 실제 설비 제어 시스템에 반영한다."
