# MOSFET Parameter Extractor
**실측 MOSFET I-V 기반 소자 파라미터 자동 추출기 — 수치미분 · 최소자승법 · 신경망 초기값 하이브리드 피팅으로 SPICE 모델 카드 생성**

소프트웨어랩(EE370) 2026-2 Term Project

> 🚧 개발 진행 중 — 각 섹션은 기능 구현에 맞춰 채워집니다.

## 1. 개요
Keithley 4200A-SCS(Clarius+ V1.14)로 직접 프로빙하여 측정한 Short/Long 채널 NMOS의
I<sub>D</sub>-V<sub>GS</sub>, I<sub>D</sub>-V<sub>DS</sub>, 바디 바이어스 데이터에서
V<sub>th</sub>, SS, μC<sub>ox</sub>, λ, γ, θ, R<sub>S</sub> 등 소자 파라미터를 자동 추출하고,
SPICE `.MODEL` 카드로 내보낸다.

## 2. 연계 강의
| 강의 | 프로젝트 내 사용 위치 |
|---|---|
| 3강 미분·적분 | g<sub>m</sub>, g<sub>ds</sub>, ∂²I<sub>D</sub>/∂V<sub>GS</sub>² 수치미분 |
| 4강 행렬·LSM | Savitzky–Golay 스무딩, V<sub>th</sub> 외삽, 바디 효과 γ 회귀, Gauss-Newton 비선형 피팅 |
| 5강 랜덤 | 측정 노이즈·공정 산포 Monte Carlo, 부트스트랩 신뢰구간 |
| 7·8강 ML/CNN | 가상 곡선으로 학습한 1D-CNN → 피팅 초기값 예측 |
| 12강 Git | 기능 단위 커밋 |

## 3. 폴더 구조
```
src/       소스코드
data/raw/  Clarius 원본 측정 데이터 (data/README.md 참고)
results/   결과 그래프·출력
slides/    발표자료
video/     발표 영상·대본
etc/       기타
```

## 4. 개발 환경
_(작성 예정)_

## 5. 빌드·실행 방법
_(작성 예정)_

## 6. 결과 요약
_(작성 예정)_

## 7. AI 활용 내역
| 도구 | 용도 | 검증 방법 |
|---|---|---|
| Claude (Claude Code) | 주제 기획 검토, Clarius xlsx 구조 분석 | 엑셀 원본·Clarius 그래프와 직접 대조 |

## 8. GitHub 저장소
_(작성 예정)_

## 9. 참고 출처
- 소프트웨어랩 강의자료 3, 4-1, 4-2, 5, 7, 8강
