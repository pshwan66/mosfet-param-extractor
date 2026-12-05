"""Clarius+ (.xlsx) 측정 파일 파서.

Clarius 엑셀 파일 구조
----------------------
- ``Run#`` 시트: 측정값. 열 이름은 ``DrainI``, ``GateV`` 등이며,
  스텝(step) 측정이면 곡선마다 ``DrainI(1)``, ``DrainI(2)`` ... 처럼 번호가 붙는다.
- ``Settings`` 시트: Run마다 한 블록씩 측정 조건이 적혀 있다.
  블록은 ``=====`` / ``RunN`` / ``=====`` 줄로 시작하고,
  ``Device Terminal`` 행부터는 열 1~4가 각 단자(Drain, Bulk, Source, Gate)에 대응한다.

이 모듈은 두 시트를 합쳐서 "곡선(Curve)" 단위로 돌려준다.
곡선 하나 = 한 단자 전압을 sweep하는 동안 나머지 단자 전압이 고정된 I-V 데이터.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Clarius 단자 이름 → 이 프로젝트에서 쓰는 짧은 이름
TERMINAL_ALIAS = {"Drain": "D", "Gate": "G", "Bulk": "B", "Source": "S"}


@dataclass
class TerminalSetting:
    """한 단자의 전압 설정 (Settings 시트의 한 열)."""

    terminal: str          # 'D', 'G', 'B', 'S'
    mode: str              # 'Voltage Bias', 'Voltage Linear Sweep', 'Voltage Step', 'Common'
    start: float           # Bias 값 또는 sweep/step 시작값 [V]
    stop: float | None     # sweep/step 끝값 [V]
    step: float | None     # 간격 [V]
    points: int | None

    @property
    def is_sweep(self) -> bool:
        return "Sweep" in self.mode

    @property
    def is_step(self) -> bool:
        return "Step" in self.mode

    def step_value(self, k: int) -> float:
        """스텝 단자의 k번째(0부터) 전압."""
        return self.start + k * self.step


@dataclass
class RunSettings:
    """Settings 시트에서 읽은 Run 한 개의 측정 조건."""

    run: str
    test_name: str
    executed: str
    speed: str
    terminals: dict[str, TerminalSetting] = field(default_factory=dict)

    @property
    def sweep_terminal(self) -> TerminalSetting:
        return next(t for t in self.terminals.values() if t.is_sweep)

    @property
    def step_terminal(self) -> TerminalSetting | None:
        return next((t for t in self.terminals.values() if t.is_step), None)


@dataclass
class Curve:
    """I-V 곡선 하나.

    v_sweep : sweep한 단자의 전압 [V]
    i_drain : 드레인 전류 [A]
    bias    : 고정된 단자 전압 {'D': 0.1, 'B': 0.0, 'S': 0.0, ...} [V]
    """

    source: str
    run: str
    sweep: str             # sweep한 단자 ('G' 또는 'D')
    v_sweep: np.ndarray
    i_drain: np.ndarray
    bias: dict[str, float]
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # BulkI, GateI 등

    @property
    def label(self) -> str:
        b = ", ".join(f"V{k}={v:g}" for k, v in sorted(self.bias.items()) if k != "S")
        return f"{self.run} (sweep V{self.sweep}; {b})"


def _to_float(x) -> float | None:
    """숫자로 바꿀 수 없거나 빈 칸(NaN, 'N/A')이면 None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def parse_settings(sheet: pd.DataFrame) -> dict[str, RunSettings]:
    """Settings 시트(header=None으로 읽은 DataFrame)를 Run별 설정으로 변환한다.

    빈 칸(N/A)이 있어도 열 위치가 유지되도록 위치 기반으로 읽는다.
    """
    runs: dict[str, RunSettings] = {}
    rows = sheet.values.tolist()
    current: RunSettings | None = None
    terminal_cols: list[str] = []
    table: dict[str, list] = {}

    def flush():
        if current is None:
            return
        for col, term in enumerate(terminal_cols, start=1):
            mode = table.get("Operation Mode", [None] * 5)[col]
            if mode is None or (isinstance(mode, float) and np.isnan(mode)):
                continue
            pts = _to_float(table.get("Number of Points", [None] * 5)[col])
            current.terminals[term] = TerminalSetting(
                terminal=term,
                mode=str(mode),
                start=_to_float(table["Start/Bias"][col]),
                stop=_to_float(table.get("Stop", [None] * 5)[col]),
                step=_to_float(table.get("Step", [None] * 5)[col]),
                points=int(pts) if pts is not None else None,
            )
        runs[current.run] = current

    for i, row in enumerate(rows):
        key = row[0] if isinstance(row[0], str) else None
        if key is None:
            continue
        key = key.strip()
        # 블록 시작: '=====' 다음 줄이 'RunN'
        if re.fullmatch(r"Run\d+", key) and i > 0 and str(rows[i - 1][0]).startswith("==="):
            flush()
            current = RunSettings(run=key, test_name="", executed="", speed="")
            terminal_cols, table = [], {}
            continue
        if current is None:
            continue
        if key == "Test Name":
            current.test_name = str(row[1])
        elif key == "Last Executed":
            current.executed = str(row[1])
        elif key == "Speed":
            current.speed = str(row[1])
        elif key == "Device Terminal":
            terminal_cols = [TERMINAL_ALIAS[str(c)] for c in row[1:5]]
        elif terminal_cols:
            table[key] = row[:5] + [None] * (5 - len(row[:5]))
    flush()
    return runs


def _split_columns(df: pd.DataFrame) -> dict[int, dict[str, np.ndarray]]:
    """'DrainI(2)' 같은 열 이름을 곡선 번호별로 묶는다. 번호가 없으면 곡선 1개(번호 1)."""
    groups: dict[int, dict[str, np.ndarray]] = {}
    for col in df.columns:
        m = re.fullmatch(r"(\w+?)(?:\((\d+)\))?", str(col))
        name, idx = m.group(1), int(m.group(2) or 1)
        groups.setdefault(idx, {})[name] = df[col].to_numpy(dtype=float)
    return groups


def _infer_settings(run: str, df: pd.DataFrame) -> RunSettings:
    """Settings 블록이 비어 있을 때 측정값 열에서 조건을 추론한다.

    전압 열(DrainV, GateV, BulkV) 중 값이 변하는 열 = sweep 단자, 일정한 열 = bias 단자.
    (스텝 측정은 열 번호로 구분되므로 여기서는 단일 곡선만 지원)
    """
    st = RunSettings(run=run, test_name="(inferred)", executed="", speed="")
    st.terminals["S"] = TerminalSetting("S", "Common", 0.0, None, None, None)
    for col, term in (("DrainV", "D"), ("GateV", "G"), ("BulkV", "B")):
        if col not in df.columns:
            continue
        v = df[col].to_numpy(dtype=float)
        if np.ptp(v) > 1e-6:
            st.terminals[term] = TerminalSetting(term, "Voltage Linear Sweep", v[0], v[-1],
                                                 float(np.median(np.diff(v))), len(v))
        else:
            st.terminals[term] = TerminalSetting(term, "Voltage Bias", float(np.round(v[0], 4)),
                                                 None, None, None)
    return st


def read_clarius(path: str | Path) -> list[Curve]:
    """Clarius xlsx 파일 하나를 읽어 곡선 리스트로 돌려준다."""
    path = Path(path)
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    settings = parse_settings(sheets["Settings"])

    curves: list[Curve] = []
    for name, raw in sheets.items():
        if not re.fullmatch(r"Run\d+", name):
            continue
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = raw.iloc[0]
        df = df.dropna(how="all")
        st = settings.get(name)
        if st is None or not st.terminals:
            st = _infer_settings(name, df)

        sweep = st.sweep_terminal
        step = st.step_terminal
        v_col = {"G": "GateV", "D": "DrainV"}[sweep.terminal]

        for k, cols in sorted(_split_columns(df).items()):
            # 고정 단자 전압: Bias/Common 단자는 설정값, Step 단자는 k번째 스텝 값
            bias = {t: s.start for t, s in st.terminals.items() if not (s.is_sweep or s.is_step)}
            if step is not None:
                bias[step.terminal] = step.step_value(k - 1)
            curves.append(
                Curve(
                    source=str(path),
                    run=name if step is None else f"{name}({k})",
                    sweep=sweep.terminal,
                    v_sweep=cols[v_col],
                    i_drain=cols["DrainI"],
                    bias=bias,
                    extra={c: v for c, v in cols.items() if c not in (v_col, "DrainI")},
                )
            )
    return curves
