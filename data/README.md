# 측정 데이터 설명

- 장비: Keithley 4200A-SCS, Clarius+ V1.14.0 (측정일 2026-11-25)
- 소자: NMOS, W = 10 µm, Short 채널(S) L = 0.35 µm / Long 채널(L) L = 10 µm, 각 1개
- 단자 연결: Drain = SMU3, Bulk = SMU1, Gate = SMU2, Source = GNDU
- 공통 설정: Speed = Normal, Compliance = 0.1 A, Current Range = Limited Auto (최소 100 pA)
- 엑셀 시트: `Run#`(측정값: DrainI, DrainV, BulkI, BulkV, GateI, GateV), `Calc`, `Settings`

## 파일 목록

| 소자 | 측정 | 파일 | 조건 |
|---|---|---|---|
| S | 출력 특성 | `VD-ID_S/VD-ID#1.xlsx` | V<sub>DS</sub> 0→3.3 V (0.02 V, 166점), V<sub>GS</sub> 0→5 V (1 V step, 6개), V<sub>B</sub>=0 |
| S | 전달 특성 (선형) | `VG-ID_0.1V_S/VG-ID#1.xlsx` | V<sub>DS</sub>=0.1 V, V<sub>GS</sub> −0.5→4 V (0.02 V, 226점) |
| S | 전달 특성 (포화) | `VG_ID_3.3V_S/VG-ID#1.xlsx` | V<sub>DS</sub>=3.3 V, V<sub>GS</sub> −0.5→4 V |
| S | 바디 효과 | `VG-ID_BODY_S/VG-ID-BODY#1.xlsx`, `..._-1#1.xlsx` | V<sub>DS</sub>=0.1 V, V<sub>B</sub>=−0.5 / −1 V |
| S | 바디 효과 (스텝) | `VG-ID_BODY_S/VG-ID-BODY_3#1.xlsx` | V<sub>DS</sub>=0.1 V, V<sub>B</sub>=−1→0 V (0.5 V step) |
| S | 바디 효과 (재측정) | `VG-ID-BODY_S_RECHECK/VG-ID-BODY#1.xlsx`, `..._N#1.xlsx` | V<sub>DS</sub>=0.1 V, V<sub>B</sub>=0 / −0.5 / −1 V (시트당 1개 조건) |
| L | 출력 특성 | `LONG/VD-ID/VD-ID_L#1.xlsx` | S와 동일 |
| L | 전달 특성 (선형) | `LONG/VG-ID-0.1/VG-ID-L#1.xlsx` | V<sub>DS</sub>=0.1 V |
| L | 전달 특성 (포화) | `LONG/VG-ID-3.3/VG-ID-L#1.xlsx`, `VG-ID-L_N#1.xlsx` | V<sub>DS</sub>=3.3 V (2회 측정) |
| L | 바디 효과 | `LONG/VG-ID-BODY/VG-ID-BODY-L#1.xlsx` | V<sub>DS</sub>=0.1 V, V<sub>B</sub>=0 / −0.5 / −1 V |

`*.png`는 Clarius 화면 캡처다.

## 측정 가이드라인의 파라미터 정의 (실험 수업 기준)
W = 10 µm이므로 "nA/µm" 기준 전류는 ×10으로 환산한다(100 nA/µm → 1 µA).

| 파라미터 | 조건 | 정의 |
|---|---|---|
| V<sub>t,ext</sub> | V<sub>DS</sub>=0.1 V | g<sub>m,max</sub> 지점 접선을 외삽한 x절편 − 0.5·V<sub>DS</sub> |
| V<sub>t,lin</sub> | V<sub>DS</sub>=0.1 V | I<sub>D</sub> = 100 nA/µm일 때의 V<sub>GS</sub> (정전류법) |
| V<sub>t,sat</sub> | V<sub>DS</sub>=3.3 V | I<sub>D</sub> = 100 nA/µm일 때의 V<sub>GS</sub> |
| SS | subthreshold | I<sub>D</sub>가 10 → 100 nA/µm로 증가할 때 필요한 ΔV<sub>GS</sub> [mV/dec] |
| I<sub>off</sub> | V<sub>DS</sub>=3.3 V | subthreshold 기울기를 V<sub>GS</sub>=0까지 외삽한 전류 |
| GIDL | V<sub>DS</sub>=3.3 V, V<sub>GS</sub>=0 | 실측 I<sub>D</sub>(V<sub>GS</sub>=0)와 외삽 I<sub>off</sub>의 비교 |
| DIBL | – | (V<sub>t,lin</sub> − V<sub>t,sat</sub>) / (3.3 − 0.1) [mV/V] |
| I<sub>dsat</sub> | V<sub>DS</sub> 0→3.3 V | 각 V<sub>GS</sub>(0~5 V)에서의 포화 전류 |
| 바디 효과 | V<sub>B</sub> = 0, −0.5, −1 V | V<sub>B</sub>에 따른 V<sub>t,ext</sub> 변화 → γ, 2φ<sub>F</sub> |

## 바디 바이어스 데이터 검증 (2026-12-05)
NMOS에 역방향 바디 바이어스(V<sub>B</sub> < 0)를 걸면 V<sub>th</sub>는 **단조 증가**하고 전류는 감소해야 한다.
정전류법 V<sub>th</sub>(I<sub>D</sub> = 1 µA, V<sub>DS</sub> = 0.1 V)로 확인한 결과는 아래와 같다. 시트와 V<sub>B</sub>의 대응은 `Settings` 시트로 확인했다.

| 데이터 | V<sub>B</sub> = 0 | −0.5 | −1 V | 판정 |
|---|---|---|---|---|
| L `VG-ID-BODY-L#1` (Run5/4/3) | 0.896 | 0.976 | 1.035 | ✅ 물리적으로 타당 → **γ 추출에 사용** |
| S `VG-ID-BODY_S_RECHECK/VG-ID-BODY#1` (Run8/7/6) | 1.055 | 1.036 | 0.875 | ❌ 방향이 반대 (V<sub>B</sub>=−1 V에서 전류 최대) |
| S `..._RECHECK/VG-ID-BODY_N#1` (Run11/10/9) | 1.074 | 1.056 | 0.913 | ❌ 위와 같은 경향 |
| S `VG-ID_BODY_S` (−0.5, −1 V 개별 측정) | – | 0.953 | 0.954 | ❌ V<sub>B</sub>에 따른 변화 없음, 기준 측정(0.827 V)보다 전류가 2배 |
| S `VG-ID_BODY_S/VG-ID-BODY_3#1` (스텝) | – | – | – | ❌ V<sub>GS</sub> = −0.5 V에서 I<sub>D</sub> ~ 0.1–0.7 mA (꺼져 있어야 함) |

→ Short 소자의 바디 바이어스 측정은 모두 **측정 오류로 분류하고 분석에서 제외**한다.
원인 후보: 바디 프로브 접촉 불량, 또는 소스/바디 접합이 순방향으로 바이어스됨. 원본 파일은 기록용으로 보관한다.

## Long 포화 영역 전달 특성 (2026-12-05, F2b)
- `LONG/VG-ID-3.3/VG-ID-L#1.xlsx`(1차, Run5): V<sub>GS</sub> = 0.6 V에서 I<sub>D</sub>가 1.6e-7 → 2.1e-5 A(×135)로 급증하고,
  1.0–1.4 V에서는 V<sub>GS</sub>가 증가하는데 I<sub>D</sub>가 감소한다 → **측정 불량으로 제외**
- `VG-ID-L_N#1.xlsx`(2차, Run7): 정상 → 사용

## SMU 전류 레인지 전환 계단 (F2b)
유효한 전달 곡선 전체에서 계단 62개를 검출했다. 계단은 항상 I<sub>D</sub> ≈ 4×10<sup>n</sup> A 직후에 나타난다
(Long 선형: 4.0e-11, 4.5e-10, 4.4e-9, 4.7e-8, 4.2e-7, 4.7e-6, 4.7e-5 A).
→ 소자 특성이 아니라 장비 레인지 전환 아티팩트로 판단. 목록: `results/f2b_steps.csv`

## 측정 시 관찰된 비이상 요소 (분석 대상)
- 전류가 decade(10배) 경계를 지날 때 곡선에 계단형 불연속이 보인다. SMU 자동 전류 레인지 전환이 원인으로 추정된다.
- V<sub>GS</sub> < 0 구간의 바닥 전류는 수십 pA로, 측정 하한(noise floor)이다.
- V<sub>DS</sub>=3.3 V에서 BulkI가 mA 수준까지 커진다. 충돌 이온화(impact ionization)에 의한 기판 전류로 추정되며 확인이 필요하다.
