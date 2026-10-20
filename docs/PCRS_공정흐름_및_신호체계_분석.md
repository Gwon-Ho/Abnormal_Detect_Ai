# PCRS_HanwhaOcean 공정 흐름 및 신호 체계 분석

> 조사 대상: `C:\Users\홍권호\source\repos\PCRS_HanwhaOcean\PCRS_HanwhaOcean\` (C#/.NET WinForms, 형강 절단 로봇 제어)
> 목적: `ai_dev_ws` AI 모듈이 절단완료 신호를 트리거로 카메라 영상을 분석하려면, 이 제어 시스템의 실제 공정 흐름과 신호 체계를 알아야 함. 2026-07-13 코드 조사 결과.

---

## 1. 자동 절단 공정의 상태머신 흐름

**핵심 구조**: 단일 정수 상태변수 `Define.GAutoSelect`를 이용한 `switch-case` 폴링 상태머신.

- **구동부**: `frmMain.cs` 365~394행의 `timAuto_Tick()` — WinForms `Timer`(이름 `timAuto`, Interval = `Define.AUTOTIME` = 200ms, `Define.cs` 283행)가 매 tick마다 `func_AutoWork.AutoWorkProcess()`를 호출
- **핵심 로직**: `func_AutoWork.cs` 24행 `AutoWorkProcess()` — 149행부터 `switch (Define.GAutoSelect)`로 분기하는 거대한 상태머신(파일 전체 약 2900줄이 거의 이 함수 하나)
- **시작/종료 진입점**: `func_AutoWork.cs` 2647행 `AutoWorkStart()`(GAutoSelect=0 리셋, timAuto 시작), 2707행 `AutoWorkEnd(int E_Select, string E_Msg)`(timAuto 정지, 상태 리셋, 완료 다이얼로그), 2781행 `AutoError_Stop(string)`

**case 번호(상태) 목록** (주석 기준, `func_AutoWork.cs`):

| case | 내용 |
|---|---|
| 0~2 | 초기화 / 원점 확인 / 레이저 관련 |
| 3 | 절단·마킹 작업 구분 (350행) |
| 4 | 절단 위치 이동 (425행) |
| 10 | 매크로 절단 JOB 생성 (640행, `CalcPos` 로직 호출) |
| 11~12 | 로봇 JOB 선택/실행 준비 (741, 897행) |
| 13 | 로봇 절단 진행 중 감시 (951행, `GRobotJobRun==true && DI[12]==1`) |
| **14** | **"절단 가공 완료"** (976행, 주석 원문) |
| **15** | **"절단 가공 완료 + 배출 보조 장치 사용 시 해제"** (1002행) — `Working_Kind=="LC"`이면 DB 로깅 발생 |
| 20~22, 28 | 마킹(문자/라인) 시퀀스 |
| 29~34, 40~45, 160~162 | 마킹 종료/피양, 언클램프, 마지막 이송 |
| 46~50, 60~70, 80~93 | 작업 준비(Ready)/제품 배출/배출보조장치 연동 |
| 100~101, 190~192 | 1회 재가공(`BT_WorkAgain`) 별도 경로 |
| 210, 115 | 레이저/이더넷 관련 보조 case |

관련 보조 파일: `func_AutoWorkReady.cs`(작업 준비 세부 시퀀스), `func_AutoWorkHome.cs`(홈 복귀), `func_AutoPLC.cs`(자동 진행 중 PLC/DIO 조건 체크, 별도 switch 다수, 823줄)

---

## 2. "절단 완료" 신호의 생성/전달

**3개의 분리된 통신 채널**:

1. **로봇 제어기(Hi5) RPC** — `Hi5.cs`: `Hi5.m_hRpc`, `HRRpc_PBackStartStop`, `HRRpc_GetCurTcp`, `HRRpc_Reset` 등. 이더넷 기반, 로봇 JOB 실행/정지·좌표조회용
2. **DIO 카드(Ajinextek AXD)** — `func_AXL.cs` 89행 `DI_ReadS_80()`, 117행 `DO_Reads_80()`, 195행 `DO_Write_Bit(int, uint)`. 물리 배선된 하드와이어 디지털 I/O
3. **미쓰비시 PLC (MX Component)** — `func_WorkBackground.cs` 152~182행 `PLC_Connect()/PLC_Read/PLC_Write()`. `DlgPLCConfig.cs`, `frmWork.cs` 878행 `Btn_PLCError_Reset_Click`(M1090/M1092/M1191 write)에서 주로 사용

**폴링 스레드**: `func_WorkBackground.cs` 18행 `Now_Status()` — 100ms 주기로 `DI_ReadS_80()/DO_Reads_80()`를 읽어 `Define.G_DI_Status[0..95]`, `Define.G_Status_DO[0..95]` 갱신. **`Define.GRobotJobRun = (Define.G_DI_Status[11] == 1)`**(50행) — "로봇 동작 중" 플래그

**"절단 완료"에 해당하는 실제 신호**:
- **DI11** = "로봇 동작 중" (`frmDIO.cs` 62행) → `Define.GRobotJobRun`. `true→false` 전환이 근본 신호
- **DI12** = "플라즈마 출력 요구", **DI48** = "배출 마그네트 상승 AS"
- case 14(976행) 조건: `GRobotJobRun==false` → case 15로 전이 → case 15(1002행) 조건 `GRobotJobRun==false && G_DI_Status[48]==1 && G_Status_DO[44]==0` 충족 시 배출 마그네트 해제 + **`Define.G_EiaParser.UpdatePartStatus(partInfo, "DONE")`** 호출 (1010행)
- 결론: **"절단완료"는 전용 단일 신호가 아니라 `GRobotJobRun`(DI11) 하강 + case 14→15 상태 전이 조합으로 판정**. PLC로 나가는 전용 "절단완료" 출력 DO는 발견 못함(미확정 — `frmDIO.Designer.cs` 전수 확인 필요)

**DB/기록으로 이어지는 지점 — 카메라 트리거 확장 포인트로 가장 적합**:
- `func_EIAParser.cs` 2320행 `UpdatePartStatus(PartSummary part, string newStatus)` — `newStatus=="DONE"`이면(2327행) `LogWorkDoneToMDB("PART", part.BlockNum, wSize, part.Part_Length.ToString(), DateTime.Now)` 호출(2337행)
- `func_EIAParser.cs` 2635행 `LogWorkDoneToMDB(...)` — Access DB **`NAR_PCRS_E.mdb`**의 **`workout` 테이블**에 `INSERT INTO workout (wKind, wName, wSize, wLength, wDoneTime) VALUES (...)`(2651행) — **실제 "파트 절단완료" 레코드가 남는 가장 명확한 지점**
- ⚠️ 이 훅은 `Working_Kind=="LC"`(1008행)일 때만 호출됨. `"RC"` 등 다른 종류는 `Define.GAuto_AR_CutLen`만 저장하고 DONE 마킹은 안 함(1015~1018행) — 전체 절단 종류를 캡처하려면 이 분기도 함께 확장 필요. ("LC"/"RC"의 정확한 의미는 도메인 확인 필요, 추정: Left-Cut/Right-Cut 계열)

---

## 3. 일시정지 / 스크랩백 조작의 기록 여부

**UI 버튼/이벤트 핸들러** (`frmWork.cs`):

- **일시정지/재시작**: 756행 `BT_WorkStop_Click`. "일시 정지" 클릭 시 `Define.GAutoWorkStop=true`, `LogManager.Info("자동 절단 시퀀스 일시정지")`(764행) → 버튼이 "재 시작"으로 전환. 재시작 시(786행) `Define.ScrapBackMove_T1==0`이어야 `LogManager.Info("자동 절단 시퀀스 재시작")`(788행) 후 재개, 아니면 "스크랩 백 복귀 완료 후 재시작하세요" 경고(812행)
  - 물리 OP 스위치(DI7)로도 동일 트리거: `frmMain.cs` 1280~1316행, `LogManager.Info("일시정지")`(1286행) — **일시정지 로직이 두 곳에 중복 구현**되어 있음에 주의
- **스크랩백 이동**: 908행 `Btn_ScrapBack_Click` → `Robot_JobExecute.SelectRun_JOB(Define.JOB_BACK_MOVE, "스크랩 백(Back) 이동")`(916행, `JOB_BACK_MOVE=45`), 상태바 텍스트만 갱신, `Define.ScrapBackMove_T1 += 60`
- **스크랩백 복귀**: 928행 `Btn_ScrapBackReturn_Click` → `SelectRun_JOB(Define.JOB_BACK_REMOVE, "스크랩 백(Back) 복귀")`(936행, `JOB_BACK_REMOVE=46`), `Define.ScrapBackMove_T1 -= 60`

**기록 여부 결론**:
- **일시정지**: `LogManager.Info(...)`(NLog) 호출은 존재하나, **프로젝트 내 NLog 설정 파일(`NLog.config` 등)을 찾지 못함** (App.config엔 `<startup>`뿐, `bin/Debug`의 `NLog.xml`은 스키마 XSD일 뿐 실제 로그 아님). 설정이 없으면 NLog는 기본적으로 아무 타겟에도 안 씀 → **실제로 파일에 남는지 불확실, 실기 확인 필요** (런타임 프로그래밍적 설정 가능성도 배제 못함)
- **스크랩백**: 이동/복귀 모두 **로그 호출이 전혀 없음** — 상태바 텍스트만 바뀌고 파일/DB 어디에도 기록 안 됨
- DB(Access MDB) 쪽에도 일시정지/스크랩백 전용 테이블/로직 없음 (`func_DataBase.cs`의 `UpdateStatusLog()`는 폼 진입/종료 로그 전용, `logs/EditSettingLog.txt`에 기록하며 본 주제와 무관)

**신규 로깅/신호 추가 적합 위치**:
- 일시정지: `frmWork.cs` 756행 `BT_WorkStop_Click`(764/788행 `LogManager.Info` 옆) — DB insert/이벤트 발행 추가 자연스러움. `frmMain.cs` 1286행(물리 스위치 경로)도 동일하게 수정 필요
- 스크랩백: `frmWork.cs` 908행 `Btn_ScrapBack_Click`, 928행 `Btn_ScrapBackReturn_Click`의 `SelectRun_JOB` 성공 `if` 블록(916~919행, 936~939행) 안

---

## 참고 — 3문항과 직접 관련 없으나 확인된 부가 정보

- `func_EIAParser.cs`는 EIA 파싱/파트 상태(`READY/WORKING/DONE`) 관리 담당, 2900줄+ — 카메라 연동 시 이 클래스의 이벤트/콜백 확장이 유력한 지점
- `packages.config`의 `NModbus.3.0.81`은 `DlgUtilityUsage.cs`에서 전력량계(Modbus TCP) 읽기용으로만 사용, 절단 공정 제어와 무관
- `error.txt`는 코드 전체에서 참조하는 곳을 찾지 못함 (추정: 수동 관리 문서 또는 레거시 파일)

---

## 다음 단계 제안

1. NLog 설정 실기 확인 (일시정지 로그가 실제로 파일에 남는지)
2. `Working_Kind` 종류 전수 확인 ("LC"/"RC" 등이 정확히 어떤 절단 유형을 뜻하는지 — 인수인계 필요 사항)
3. `func_EIAParser.cs`의 `LogWorkDoneToMDB()` 호출 지점에 CCTV 트리거(ISAPI 또는 USB릴레이) 연동 코드 추가 검토 → `CCTV_PLC_연동_방안.md`와 연계
4. 일시정지/스크랩백에 대한 DB 로깅 신규 추가 검토 (현재 미기록 상태)

---

## 4. SS_RPCM 벤더 매뉴얼 대조 (2026-07-15 추가)

> 출처: `C:\Users\홍권호\source\repos\PCRS_HanwhaOcean\SS_RPCM 매뉴얼_배이사.pptx` (74쪽, 형강 절단 로봇시스템 1-11호기 Manual, 3차 REVIEWED 2022.03.02). 현행 프로젝트와 UI 디자인은 다르나 기능은 유사 — 공정/신호의 **권위 있는 도메인 근거**로 활용. 코드 조사로 남았던 몇몇 미확정 항목을 이 매뉴얼이 보완함.

**공정 흐름(매뉴얼 확정)**: 작업 준비 → 작업 시작/가공중 → 마지막 작업 → 제품 배출·종료. 세부: 자재 투입(전단라인 PLC 요청/수동) → 인입 연동 푸셔(T2) 클램핑·원점 투입·길이측정 → nc 로드(NEST/Gap) → **최초 자동 기준점 계측(터치센싱)** → 마킹/절단 순차(곡마킹은 최초 계측 후 일괄 우선) → 잔재 처리(배출보조 T3: 마그네트 ON·하강) → 제품 배출(배제 컨베이어 T1).

**부가축 구성(S11)**: T1=배제(배출)컨베이어, T2=인입 연동 푸셔, T3=배출 보조 서보(마그네트), T4=마킹 장치 서보. **HI5 JOB(S12)**: 0011=매크로절단, 0012=문자마킹, 0013=라인/곡마킹, 0045=스크랩 BACK 이동(T1-160/T2-180).

**🔑 카메라(S24, S26)**: 작업모드 UI에 **CH1:WEB / CH2:FLANGE 듀얼 실시간 뷰 + 녹화/녹화정지 버튼이 이미 내장**됨. 카메라 = **한화테크윈 CCTV QNB-2080RH**. → CCTV 연동 시 신규 배선/장비 없이 기존 프로그램의 카메라 피드·녹화 트리거를 재활용할 여지가 큼. (단, `CCTV_PLC_연동_방안.md`의 "하이크비전 NVR" 전제와 브랜드가 다름 — 현행 설비의 카메라/NVR 구성 실기 확인 필요.)

**🔑 일시정지 기록(S18)**: 매뉴얼 시스템은 `log_history`(관리 LOG) 테이블에 프로그램 시작/종료, 관리모드 진입, 팁교환 시작/완료, **일시정지·재시작**을 저장한다고 명시. → 코드 조사에서 "NLog 설정 없어 불확실"했던 부분의 설계 의도가 DB 로깅임을 시사(현행 코드 구현과 대조 필요).

**절단완료 실적(S20)**: `workout` = 생산(작업) 실적 저장, 상위로 일일 실적 전송. `LogWorkDoneToMDB()` 조사 결과와 일치.

**산출물**: 위 내용을 `한화오션 공정 시퀀스 및 AI 기능.pptx`(12쪽)로 정리 — ①공정 시퀀스 ②절단완료 데이터 확보 파이프라인 ③AI 인지·대응. 빌드 스크립트: `scratchpad/build_deck.py`.
