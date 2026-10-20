# PCRS_HanwhaOcean 전체 구조 분석서 — SS_RPCM 매뉴얼 대비 차이 중심

## 0. 문서 목적과 근거

이 문서는 한화오션 형강 절단 로봇 제어 시스템(`PCRS_HanwhaOcean`, C#/.NET WinForms)의 구조를 **공정 시퀀스**와 **DI/DO 신호 체계** 두 축으로 분석한다. 프로젝트는 벤더 표준 매뉴얼(`SS_RPCM 매뉴얼_배이사.pptx`, 74쪽, 2022 기준)을 바탕으로 하지만, 실제로는 한화오션 현장에 맞춰 상당 부분이 확장·변경된 별도 프로젝트다. 따라서 매뉴얼을 기준선으로 놓고 실제 코드와의 차이(delta)를 식별하는 데 초점을 둔다.

분석에 사용한 근거는 세 가지이며, 신뢰 우선순위는 다음과 같다.

| 근거 | 성격 | 역할 |
|---|---|---|
| 실제 소스 코드 (47개 .cs) | Ground truth | 최종 판단 기준 |
| `251119_권용섭_Only한화오션DIO.xlsx` | 한화오션 전용 설계 스펙 | DI/DO·PLC·JOB 정의의 실제값 |
| `SS_RPCM 매뉴얼_배이사.pptx` | 벤더 표준(삼성중공업 계열) | 비교 기준선 |

아래에서 "매뉴얼"은 SS_RPCM 표준, "실제"는 코드 및 한화 DIO 스펙을 가리킨다. 코드로 직접 확인한 사실과 추정을 구분해 표기한다.

---

## 1. 시스템 아키텍처 개요

### 1.1 제어 계층 구성

실제 프로젝트는 PC(제어 SW)를 중심으로 5개의 외부 장치와 통신한다. 매뉴얼은 이 중 로봇·PLC·DIO 3계층만 다루지만, 실제는 플라즈마와 라인센서 통신이 추가되어 있다.

| 계층 | 장치 | 통신 방식 | IP / 포트 | 근거 |
|---|---|---|---|---|
| 로봇 제어기 | HI5 (현대로보틱스) | RPC (이더넷) | 192.168.1.21 | `Hi5.cs`, `Define.GRobot_IP` |
| 시퀀스 PLC | 미쓰비시 (MX Component) | ActUtlType, Station 1 | 192.168.0.2 | `func_WorkBackground.PLC_Connect()` |
| 물리 DIO | 아진엑스텍 (Ajinextek) | PCI 카드 (80점 I/O) | — | `func_AXL.cs`, `AXL.cs` |
| 플라즈마 | 하이퍼썸 XPR-300 | 시리얼 | `>603 cB9<` 주기 송신 | `func_WorkBackground.Plasma_Status()` |
| 라인센서 | Baumer 라인 레이저 | 시리얼 | `LineSensor_*` | `Define` LineSensor 변수군 |

> 마킹기(스마트마킹) 시리얼 통신도 별도 존재한다. IP는 코드값(`Define.cs`)과 DIO 스펙(PLC=192.168.1.2)이 한 자리 다르므로 현장 확인이 필요하다.

### 1.2 폴링 스레드 구조

- `func_WorkBackground.Now_Status()` — 100ms 주기로 `DI_ReadS_80()` / `DO_Reads_80()`를 읽어 `Define.G_DI_Status[0..95]`, `Define.G_Status_DO[0..95]`를 갱신한다. 동시에 `GRobotReadyON = G_DI_Status[10]`, `GRobotJobRun = G_DI_Status[11]`을 즉시 반영한다.
- `func_WorkBackground.Plasma_Status()` — 플라즈마 시리얼 하트비트 전용 독립 루프(500ms).
- `frmMain.timAuto` — 200ms(`Define.AUTOTIME`) 주기로 자동 공정 상태머신(`func_AutoWork.AutoWorkProcess()`)을 구동한다.

### 1.3 소스 구성 (기능군)

47개 소스 파일(Designer 제외)의 역할군은 다음과 같다.

| 기능군 | 주요 파일 |
|---|---|
| 진입/메인 | `Program.cs`, `frmMain.cs`, `DlgSplash.cs` |
| 4대 모드 | `frmWork`(작업), `frmManage`(관리), `frmSearch`(현황조회), `frmManual`(수동조작) |
| 자동 상태머신 | `func_AutoWork`(메인), `func_AutoWorkReady`, `func_AutoWorkHome`, `func_AutoPLC`, `func_WorkBackground` |
| EIA·데이터 | `func_EIAParser`, `DlgEIAStatusEdit`, `func_CodeLoad`, `func_DataBase` |
| 로봇·모션 | `Hi5`(RPC), `Robot_JobExecute`, `func_VariousOP`(계측 등) |
| 매크로·형상 | `DrawCode`, `func_Marking`, `DlgBevelAdj`, `DlgTopAdjust`, `DlgSetValueT` |
| 물리 I/O | `AXA/AXD/AXHS/AXL/AXM`(Ajinextek 래퍼), `func_AXL` |
| 전역·유틸 | `Define`(전역 상태), `LogManager`, `func_ControlExtensions` |

폼 명칭은 매뉴얼과 다르다. 매뉴얼 `frmHD_Main→frmMain`, `frmHand→frmManual`, `frmMacroCut→frmMacroCutTest`, `DlgDIOView→frmDIO`, `DlgCPosMove→frmCenterCorrection`. 매뉴얼에 있던 `DlgSelectNEST`(NEST 선택)는 실제에 없고, 대신 `func_EIAParser`·`DlgEIAStatusEdit`가 그 역할을 대체한다(2절 참조).

---

## 2. 공정 시퀀스 (자동 절단 상태머신)

### 2.1 구동 구조

자동 공정은 단일 정수 상태변수 `Define.GAutoSelect`를 이용한 `switch-case` 폴링 상태머신이다. `func_AutoWork.cs`(약 2,900줄)의 `AutoWorkProcess()`가 200ms마다 호출되며, 149행부터 거대한 `switch (GAutoSelect)`로 분기한다. 보조 상태머신으로 준비(`func_AutoWorkReady`), 홈복귀(`func_AutoWorkHome`), PLC 연동(`func_AutoPLC`), 계측(`GAutoSensing_Select`)이 별도로 돈다.

진입 가드(144행): `GAutoWorkStop / GAutoAction / GEmergencyStop / GRobotError / !GRobotReadyON / !GAutoRUN / GConvHome` 중 하나라도 참이면 즉시 반환한다.

### 2.2 실제 case 흐름과 매뉴얼 대응

| case | 코드 주석/역할 | 매뉴얼 대응 단계 |
|---|---|---|
| 0 | 초기화, 마킹 시작위치 변수 전송, HOME 이동 진입 | 작업 시작 준비 |
| 1 | **자재 기준점 계측 분기 (레이저 우선 → 터치)** | 최초 자동 기준점 계측 |
| 2 / 210 | 계측 결과 검증, 범위 초과 시 보정 폼 대기 | (매뉴얼에 없는 보정 흐름) |
| 3 | 절단/마킹 작업 구분, 파트 상태 `WORKING` 갱신 | 가공 순서에 따라 마킹/절단 |
| 4 | 절단 위치 이동 | 작업 원점 투입 |
| 10~12 | 매크로 절단 JOB 생성·선택·실행 준비 | 매크로 절단 |
| 13 | 로봇 절단 진행 감시 (`GRobotJobRun && DI[12]`) | (가공 중) |
| **14** | **절단 가공 완료** | 가공 완료 |
| **15** | **절단 완료 + 배출 보조 해제 / 파트 DONE 기록** | 제품 배출 준비 |
| 20~22, 28 | 마킹(문자/라인) 시퀀스 | 마지막 피스 마킹 |
| 29~34, 40~48, 160~162 | 마킹 피양·언클램프·마지막 이송·배출 준비 | 마지막 작업 |
| 45/46, 60~93 | 스크랩백·제품 배출·배출보조 연동 | 제품 배출·종료 |

매뉴얼의 선형 흐름(작업 준비 → 가공 → 완료 → 배출)은 실제 코드에서도 큰 골격은 유지되나, **계측·보정 분기(case 1·2·210)와 소형 잔재 처리 훅(case 13)이 추가**되어 있다.

### 2.3 계측 단계의 이원화 (실제 추가분)

case 1에서 기준점 계측은 **라인 레이저를 1순위, 터치 센싱을 대안**으로 처리한다.

```text
case 1:
  if (!GLaser_NotUse)      MeasureStanMove_Laser(...)  → "자재 기준점 계측 : 레이저"
  else if (!GTS_NotUse)    MeasureStanMove_Touch(...)  → "자재 기준점 계측 : 터치 센싱"
```

매뉴얼은 터치 센싱(JOB 106~108)만 언급하지만, 실제는 Baumer 라인센서 기반 레이저 계측이 추가되고 터치 센싱 JOB도 109~112(Web/WebAngle/Flange 세분)로 확장됐다. 계측값이 허용범위를 벗어나면 보정 폼(`frmCenterCorrection`)을 띄우고 case 210에서 폼이 닫힐 때까지 대기하는 비동기 흐름이 있다(매뉴얼에 없음).

### 2.4 "절단 완료" 판정 (case 13→14→15)

절단 완료는 전용 단일 신호가 아니라 신호 조합과 상태 전이로 판정된다. 아래 인덱스는 모두 한화 DIO 매핑과 일치함을 코드로 확인했다.

```text
case 13: GRobotJobRun == true && DI[12]==1(플라즈마 출력요구)  → 절단 진행 중
case 14: GRobotJobRun == false                                → "절단 가공 완료"
         DI[48](배출 마그네트 상승 AS)==1 && DO[44](마그네트 ON)==0 → case 15
case 15: 위 조건 재확인 후
         Working_Kind == "LC" → UpdatePartStatus(part, "DONE")  ← 파트 완료 확정 지점
         Working_Kind == "RC" → GAuto_AR_CutLen 저장(다음 SC용)
```

- `GRobotJobRun`(= `G_DI_Status[11]` = X011 로봇 동작중)의 `true→false` 하강이 근본 신호다.
- **DONE 마킹은 `Working_Kind == "LC"`일 때만** 발생한다. 다른 종류(RC 등)는 별도 처리되므로, 전체 절단을 캡처하려면 이 분기를 함께 고려해야 한다.
- case 13에는 KYS의 TODO 주석이 있다 — "이전 절단 위치와 현재 절단 위치 거리가 100~300이면 **소형 잔재 처리 알림** + 작업 정지·재시작". 즉 제어 코드 자체에 잔재 처리 훅 자리가 이미 예정되어 있어, AI 돌발상황 판단과 직접 연결할 지점이다.

### 2.5 Working_Kind 종류 (매뉴얼 미기재)

case 3의 분기에서 파트별 작업 종류가 7종으로 구분된다(코드 확인).

| Working_Kind | 분류 | 추정 의미 |
|---|---|---|
| LC / RC / HC / SC | CUT (절단) | L=좌/R=우 End Cut, H·S 계열은 확인 필요 |
| RM / LM / TM | MARK (마킹) | TM=문자(Text) 마킹으로 코드상 사용, R/L 계열 확인 필요 |

`LC`는 파트 완료(DONE) 기준, `RC`는 다음 상부 절단(SC)용 위치 저장에 쓰인다. 알파벳 의미는 코드 동작으로 일부만 확정되며, 정확한 정의는 인수인계 확인이 필요하다.

---

## 3. 신호 체계 (DI/DO)

### 3.1 3중 I/O 공간

실제 시스템의 신호는 서로 다른 3개 공간에 존재하며, 번호 체계가 겹쳐 혼동하기 쉽다.

| 공간 | 범위 | 읽는 주체 | 코드 접근 |
|---|---|---|---|
| PC 물리 DIO (Ajinextek) | X000~X079 / Y000~Y079 | PC | `G_DI_Status[]` / `G_Status_DO[]` |
| 로봇 HI5 인터록 DIO | DI01~DI18 / DO01~DO15 | 로봇↔PC | HI5 JOB 내부 + 판넬 인터록 |
| 시퀀스 PLC (미쓰비시) | M/D 디바이스 | PLC↔PC | MX Component `GetDevice/SetDevice` |

> 주의: 매뉴얼의 "DI11 = 클램프 OFF AS"는 **로봇 HI5 DIO 공간**의 DI11이고, 코드의 `GRobotJobRun = G_DI_Status[11]`은 **PC 물리 DIO 공간**의 X011(로봇 동작중)이다. 번호는 같아도 다른 신호다.

### 3.2 매뉴얼 대비 최대 차이 — 비상정지 4분할과 +3 시프트

매뉴얼 PC DI는 X000을 단일 "비상정지"로 두지만, 한화오션은 비상정지를 **4개로 분할**했다. 이 때문에 X004부터 이후 모든 PC 입력 매핑이 **+3만큼 밀린다.**

| 항목 | 매뉴얼(SS_RPCM) | 한화오션(실제) |
|---|---|---|
| X000 | 비상정지 SW | 비상정지 SW (OP) |
| X001 | 시작/재시작 SW | 비상정지 SW (MAIN PANEL) |
| X002 | 로봇 원점 SW | 비상정지 SW (ROBOT) |
| X003 | 팁교환 SW | 비상정지 SW (PLC) |
| X008 | **로봇 동작중** | 이상해제 SW |
| X011 | 로봇 원위치 | **로봇 동작중** |
| X012 | 플라즈마 REAL ON | 플라즈마 출력 요구 |

이 시프트가 실제 코드에 반영되어 있음은 다음으로 확증된다.

```text
func_WorkBackground.Now_Status():
  GRobotJobRun = (G_DI_Status[11]==1)        // X011 = 로봇 동작중  ✓ 한화
  플라즈마 로직: DI[12]==1 && DI[13]==0 && DI[0]==0 && DI[1]==0 && DI[2]==0 && DI[3]==0
                 // DI[0..3] 네 개 비상정지를 모두 검사  ✓ 4분할 확증
```

즉 코드는 매뉴얼이 아니라 한화 DIO 매핑을 따른다. 시퀀스에서 실제 사용되는 주요 인덱스(모두 한화 매핑과 일치 확인)는 다음과 같다.

| 코드 인덱스 | 신호 (한화 매핑) | 사용처 |
|---|---|---|
| DI[10] | 로봇 ON(준비) | `GRobotReadyON` |
| DI[11] | 로봇 동작중 | `GRobotJobRun` (절단완료 판정 근본신호) |
| DI[12] | 플라즈마 출력 요구 | 플라즈마 제어, case 13 |
| DI[22] | 플라즈마 REAL ON | 피어싱 플로우 해제 |
| DI[23] | 투입 푸셔 HOME | case 0 준비 판정 |
| DI[24]/[26] | 제품감지 전진 / 클램프 OFF | case 0 준비 판정 |
| DI[36] | 원자재 길이 원점 PH | HOME 판정 |
| DI[37] | 투입 상부가압 해제 AS | case 1 진입 |
| DI[48] | 배출 마그네트 상승 AS | case 14/15 완료 판정 |
| DO[16]/[63] | 플라즈마 ON / 쉴드 피어싱 | 플라즈마 출력 |
| DO[42]/[43]/[44] | 마그네트 상승/하강/ON | case 14 배출보조 |

### 3.3 확장된 출력·센서 (한화 추가분)

매뉴얼 대비 PC DIO가 X055→X079, Y055→Y079로 확장되며 다음이 추가됐다.

- **배출부 대폭 확장**: 배출 푸셔 #1~#6, 배출 만재센서 #1~#6, 배출 마그네트(HOME/LIMIT±/상승).
- **PLC↔PC 인터록**: 비상정지(X068/Y058), 통신이상(X069/Y059), 마킹기 틸팅 홈(X070/Y060).
- **센서 추가**: 터치센서 READY(X074), 플라즈마 터치(X075), 메인에어 확인(X077), 라인센서 OPEN/CLOSE(Y061/Y062), 쇼크센서 OFF(Y064), 레이저센서 전원(Y066).
- **로봇 DIO**: DI18(확인필요), DO09(외부 비상정지 중)이 매뉴얼 대비 추가.

### 3.4 PLC 서보 2축화 (매뉴얼 대비 핵심 차이)

매뉴얼은 마킹 장치를 HI5 부가축 T4(직동 서보)로 처리하지만, 한화오션은 **미쓰비시 QD77MS 2축 서보**를 PLC로 직접 제어한다.

| 축 | 역할 | 매뉴얼 | 한화오션 |
|---|---|---|---|
| 1축 서보 | 자재 투입 (토크 제어 소재정렬) | — | O |
| 2축 서보 | **마킹기 틸팅 (각도 제어)** | X (T4 직동) | O |

코드에도 이 계층이 반영되어 있다(`Define`): `GAutoPLCAutoInputRun`, `GAutoPLCAutoMarkingRun`, `PLC_AutoInput_Origin/Home/Comp`, `PLC_MarkTilting_Origin/Home/MoveComp`, `MarkTilting_MoveVal`. PLC 프로토콜은 M1090(작업허가)·M2090(소재정렬 완료)·M1191(마킹위치 이동요구)·M2191(완료) 등 인터록과 D11xxx/D12xxx 데이터 워드로 구성된다.

### 3.5 확장된 비상정지·에러 체계

`Define`에 12종 비상정지 플래그가 있다: 와이어센서(`GEMG_WireSensor`), PLC E버튼, 배출 E버튼, 로봇 부스 도어(`GEMG_RobotBooth`), 펜스 도어, 모터 트립(`GEMG_MotorTrip`), 도어 패스, 인입푸셔 MAX, 마킹 충돌 위험 등. 이는 PC 에러코드 E0001~E0020, PLC 모터 트립(M01~M13), 부스/펜스 슬라이드 OPEN 감시와 연결된다. 매뉴얼의 단일 비상정지 대비 안전 체계가 크게 세분화됐다.

---

## 4. 핵심 차이(Delta) 요약

| # | 축 | 매뉴얼(SS_RPCM) | 한화오션(실제) | 영향 |
|---|---|---|---|---|
| 1 | 비상정지 | 단일(X000) | 4분할(OP/MAIN/ROBOT/PLC) | PC DI 전체 +3 시프트, 안전 로직 재작성 |
| 2 | 가공 데이터 | .nc 파일 + NEST 선택 | EIA 파서(`func_EIAParser`) | 파트 상태 READY/WORKING/DONE 관리 |
| 3 | 마킹 구동 | HI5 부가축 T4(직동) | 미쓰비시 PLC 2축(틸팅) | PLC 통신 계층 대폭 추가 |
| 4 | 기준점 계측 | 터치 센싱만 | 라인 레이저(Baumer) + 터치 | case 1 이원 분기, 보정 폼 흐름 |
| 5 | 배출부 | 실린더 #1~#3 | 푸셔 #1~#6, 만재센서 6개, 마그네트 | DIO 확장, 배출 시퀀스 변경 |
| 6 | 베벨(개선) | 요목표 수준 | `DlgBevelAdj`, 단차/각도/융해 보정 | 매크로 생성 로직 확장 |
| 7 | DB | `RPCM_SS.mdb`(9테이블) | `NAR_PCRS.mdb` + 실적 `NAR_PCRS_E.mdb` | Jet OLEDB 4.0, workout 분리 저장 |
| 8 | 통신 | 로봇+PLC+DIO | +플라즈마 시리얼 +Baumer 라인센서 | 독립 통신 스레드 추가 |

> 매크로 수(매뉴얼 관리코드 387 vs `macro_name` 252 등)와 폼 존재 여부(매뉴얼 전용 대화창들)의 차이는 이번 두 축(공정·신호) 범위 밖이라 별도 검토 대상으로 남긴다.

---

## 5. AI 연계 관점 시사점

이 구조 분석은 CCTV·AI 돌발상황 판단 연계와 직접 맞닿는다.

- **절단완료 트리거 지점**: `func_EIAParser.LogWorkDoneToMDB()`(→ `NAR_PCRS_E.mdb`의 workout 테이블 INSERT)가 실제 파트 완료가 기록되는 가장 명확한 지점이다. 여기가 CCTV 클립 트리거 확장에 적합하다.
- **소형 잔재 훅**: case 13의 KYS TODO(절단 위치 간격 100~300 소형 잔재 알림)는 AI 잔재 판단 결과를 제어에 반영할 자연스러운 연결점이다.
- **계측 데이터 활용**: 라인 레이저(Baumer) 계측값은 자재 형상·기준점 정보를 담아, 향후 절단 형상 메타데이터로 AI 판단과 결합할 수 있다.
- **상태 신호 결합**: `GRobotJobRun`, `DI[48]`(배출 마그네트), `DO[44]` 등은 절단완료·배출 상태를 나타내므로, Rule Engine에서 영상 판정과 결합하는 근거로 쓸 수 있다.

---

## 6. 추가 확인 필요 사항

- `Working_Kind` 알파벳(LC/RC/HC/SC/RM/LM/TM)의 정확한 현업 정의.
- PLC IP 불일치(코드 192.168.0.2 vs DIO 스펙 192.168.1.2)의 실제값.
- 매크로 관리코드 수(387 vs 252)와 매크로 생성 방식 차이 — 범위 밖, 별도 분석 필요.
- 매뉴얼 전용 대화창(`DlgSelectNEST`, `DlgWorkNow`, `DlgLogManage` 등)의 실제 대체 여부.
- 라인센서·플라즈마 계층의 전단(투입)라인 PLC 인터록이 삼성중공업 기준으로 표기된 부분의 한화 현행 적용 여부.
