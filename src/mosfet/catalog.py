"""측정 데이터 카탈로그: 소자 정보와 '어떤 파일을 어떤 분석에 쓰는지'를 한 곳에 정리한다.

데이터 검증 근거는 data/README.md 참고.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .clarius import Curve, read_clarius

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


@dataclass(frozen=True)
class Device:
    name: str
    W: float  # [m]
    L: float  # [m]


DEVICES = {
    "S": Device("Short", W=10e-6, L=0.35e-6),
    "L": Device("Long", W=10e-6, L=10e-6),
}

# (소자, 측정 종류, 파일, 사용 여부, 메모)
#   측정 종류: 'transfer_lin' (VD=0.1 V), 'transfer_sat' (VD=3.3 V),
#              'output' (VD sweep, VG step), 'body' (VD=0.1 V, VB 변화)
MEASUREMENTS = [
    ("S", "transfer_lin", "VG-ID_0.1V_S/VG-ID#1.xlsx", True, "Settings 비어 있음 → 데이터 열로 조건 추론"),
    ("S", "transfer_sat", "VG_ID_3.3V_S/VG-ID#1.xlsx", True, ""),
    ("S", "output", "VD-ID_S/VD-ID#1.xlsx", True, ""),
    ("S", "body", "VG-ID_BODY_S/VG-ID-BODY#1.xlsx", False, "VB에 따른 Vth 변화 없음"),
    ("S", "body", "VG-ID_BODY_S/VG-ID-BODY_-1#1.xlsx", False, "VB에 따른 Vth 변화 없음"),
    ("S", "body", "VG-ID_BODY_S/VG-ID-BODY_3#1.xlsx", False, "off 상태(VG<0)에서 mA급 전류"),
    ("S", "body", "VG-ID-BODY_S_RECHECK/VG-ID-BODY#1.xlsx", False, "VB=-1 V에서 Vth 최소 (방향 반대)"),
    ("S", "body", "VG-ID-BODY_S_RECHECK/VG-ID-BODY_N#1.xlsx", False, "VB=-1 V에서 Vth 최소 (방향 반대)"),
    ("L", "transfer_lin", "LONG/VG-ID-0.1/VG-ID-L#1.xlsx", True, ""),
    ("L", "transfer_sat", "LONG/VG-ID-3.3/VG-ID-L#1.xlsx", False,
     "1차 측정: 0.6 V에서 ×135 급증, 1.0–1.4 V에서 VG 증가에도 I_D 감소 → 측정 불량 (F2b)"),
    ("L", "transfer_sat", "LONG/VG-ID-3.3/VG-ID-L_N#1.xlsx", True, "2차 측정 (재측정, 사용)"),
    ("L", "output", "LONG/VD-ID/VD-ID_L#1.xlsx", True, ""),
    ("L", "body", "LONG/VG-ID-BODY/VG-ID-BODY-L#1.xlsx", True, "VB=0/-0.5/-1 V, Vth 단조 증가 확인"),
]


def load(device: str, kind: str, include_invalid: bool = False) -> list[Curve]:
    """소자('S'/'L')와 측정 종류에 해당하는 곡선을 모두 읽어 온다."""
    curves: list[Curve] = []
    for dev, k, rel, valid, _ in MEASUREMENTS:
        if dev == device and k == kind and (valid or include_invalid):
            curves.extend(read_clarius(RAW / rel))
    return curves
