# ibexQuant\tests\support\calendars.py

"""Reference documents of the intraday calendar, written for tests (ADR 0019, I1.13)."""

from __future__ import annotations

from pathlib import Path

B3_CALENDAR = """\
version: 1
calendar: b3
description: B3 trading days
source: B3, calendário de negociação
complete_from: 2026-01-01
complete_to: 2027-12-31
holidays:
  - {date: 2026-02-16, name: Carnaval}
  - {date: 2026-02-17, name: Carnaval}
  - {date: 2026-10-12, name: Nossa Senhora Aparecida}
  - {date: 2026-11-02, name: Finados}
  - {date: 2026-11-20, name: Consciência Negra, source: Ofício Circular 054/2025-VNC}
  - {date: 2026-12-24, name: Véspera de Natal}
  - {date: 2026-12-25, name: Natal}
  - {date: 2026-12-31, name: Expediente interno}
  - {date: 2027-01-01, name: Confraternização Universal}
  - {date: 2027-02-08, name: Carnaval}
  - {date: 2027-02-09, name: Carnaval}
"""

TRADING_HOURS = """\
version: 1
calendar: b3
groups:
  - group: index_futures
    products: [WIN, IND]
    regimes:
      - effective_from: 2026-03-09
        effective_to: 2026-11-02
        source: Ofício Circular 005/2026-PRE
        pre_opening: "08:55"
        continuous_start: "09:00"
        continuous_end: "18:25"
        closing_call_end: "18:30"
        expiring_contract_end: "17:00"
        settlement_start: "17:00"
        settlement_end: "17:15"
        notes: closing_call_end observed in the trades
      - effective_from: 2026-11-03
        source: Ofício Circular 055/2026-VNC
        pre_opening: "08:55"
        continuous_start: "09:00"
        continuous_end: "18:25"
        closing_call_end: "18:30"
        expiring_contract_end: "18:00"
        settlement_start: "18:00"
        settlement_end: "18:15"
    exceptions:
      - session: 2027-02-10
        source: Ofício Circular 057/2026-VNC
        pre_opening: "12:55"
        continuous_start: "13:00"
        notes: Quarta-feira de Cinzas
"""

CONTRACT_SPECS = """\
version: 1
products:
  - product: WIN
    name: Futuro Mini de Ibovespa
    calendar: b3
    specs:
      - effective_from: 2026-01-01
        multiplier: 0.20
        tick_size: 5
        contract_months: [G, J, M, Q, V, Z]
        expiry_rule: wednesday_nearest_15th
        source: B3, especificação do Futuro Mini de Ibovespa
"""

COVERAGE_GAPS = """\
version: 1
gaps:
  - session: 2026-08-11
    feeds: [deriv]
    reason: Not collected.
    reference: incident 2026-11-25
  - session: 2026-08-20
    feeds: [rv, deriv]
    reason: Not collected.
    reference: incident 2026-11-25
"""


def write(root: Path, relative: str, text: str) -> Path:
    """Write ``text`` at ``root / relative``, creating folders."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_references(root: Path) -> Path:
    """Write every reference document of the intraday calendar under ``root``."""
    write(root, "calendars/b3.yaml", B3_CALENDAR)
    write(root, "intraday/trading_hours.yaml", TRADING_HOURS)
    write(root, "intraday/coverage_gaps.yaml", COVERAGE_GAPS)
    write(root, "futures/contract_specs.yaml", CONTRACT_SPECS)
    return root
