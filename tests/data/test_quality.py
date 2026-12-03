# ibexQuant\tests\data\test_quality.py

"""The review of moves kept raw in the ledger (ADR 0013, H3.12, amendment of 2026-12-02)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from support.universe import DAY, write_base, write_portfolios

from ibexQuant.cli import EXIT_OK, EXIT_USAGE, main
from ibexQuant.data.adjustment import build_adjustment_factors
from ibexQuant.data.dataset import B3Dataset
from ibexQuant.data.quality import REVIEW_COLUMNS, classify_jumps, review_jumps
from ibexQuant.data.reference.corporate_action_overrides import ActionOverrides
from ibexQuant.data.reference.corporate_actions import build_corporate_actions
from ibexQuant.data.store import DATA_ROOT_ENV_VAR, DataStore
from ibexQuant.data.store import config as config_module
from ibexQuant.data.universe import LiquiditySettings, PeriodOverrides, build_universe

SESSIONS = pd.bdate_range("2024-01-01", periods=20)


def jump(
    security: str, day: int, previous: int | None, status: str = "unexplained_jump"
) -> dict[str, object]:
    return {
        "security_id": security,
        "ticker": security[:5],
        "isin": security,
        "session_date": SESSIONS[day],
        "previous_session": SESSIONS[previous] if previous is not None else pd.NaT,
        "status": status,
        "previous_close": 1.0,
        "open": 10.0,
        "open_ratio": 10.0,
    }


def membership(**days: tuple[int, int]) -> pd.DataFrame:
    """Member of the index from the first to the last session given, by security."""
    member = pd.DataFrame(False, index=SESSIONS, columns=sorted(days))
    for security, (first, last) in days.items():
        member.iloc[first : last + 1, member.columns.get_loc(security)] = True
    return member


# --- The rule ---


def test_a_move_reaches_a_member_session_after_start_within_the_warmup() -> None:
    member = membership(JOINS=(8, 19), LATE=(15, 19), BEFORE=(0, 3), HELD=(0, 19))
    jumps = pd.DataFrame(
        [
            jump("JOINS", 5, 4),  # member 3 sessions after the move: reaches
            jump("LATE", 5, 4),  # member 10 sessions after: beyond a warmup of 5
            jump("BEFORE", 6, 5),  # member only before the move
            jump("HELD", 2, 1),  # member on the move, but before the study starts
            jump("OUTSIDE", 5, None),  # never a member, no previous session
        ]
    )
    review = classify_jumps(jumps, SESSIONS, member, SESSIONS[4], warmup=5)
    assert list(review.columns) == list(REVIEW_COLUMNS)
    by = review.set_index("security_id")
    assert by["reaches_study"].to_dict() == {
        "HELD": True,
        "JOINS": True,
        "LATE": False,
        "BEFORE": False,
        "OUTSIDE": False,
    }
    assert by.loc["JOINS", "first_reach"] == SESSIONS[8]
    assert by.loc["HELD", "first_reach"] == SESSIONS[4]  # the study's first session
    assert pd.isna(by.loc["LATE", "first_reach"])
    assert by["member_at_jump"].to_dict() == {
        "HELD": True,
        "JOINS": False,
        "LATE": False,
        "BEFORE": False,
        "OUTSIDE": False,
    }
    assert review["session_date"].is_monotonic_increasing


def test_membership_on_the_previous_session_counts_at_the_move() -> None:
    member = membership(LEFT=(0, 4))
    review = classify_jumps(pd.DataFrame([jump("LEFT", 6, 4)]), SESSIONS, member, SESSIONS[0], 0)
    assert review.loc[0, "member_at_jump"]
    assert not review.loc[0, "reaches_study"]


def test_silence_before_a_move_marks_break_candidates() -> None:
    sessions = pd.bdate_range("2023-01-02", periods=100)
    jumps = pd.DataFrame([jump("DORMANT", 0, None)]).assign(
        session_date=[sessions[80]], previous_session=[sessions[10]]
    )
    quiet = pd.DataFrame([jump("QUIET", 0, None)]).assign(
        session_date=[sessions[50]], previous_session=[sessions[0]]
    )
    review = classify_jumps(
        pd.concat([jumps, quiet]), sessions, pd.DataFrame(index=sessions), sessions[0], 0
    )
    by = review.set_index("security_id")
    assert by["gap_sessions"].tolist() == [49, 69]
    assert by["break_candidate"].to_dict() == {"QUIET": False, "DORMANT": True}


def test_a_move_without_a_previous_session_has_no_gap() -> None:
    review = classify_jumps(
        pd.DataFrame([jump("NEW", 3, None)]),
        SESSIONS,
        pd.DataFrame(index=SESSIONS),
        SESSIONS[0],
        5,
    )
    assert pd.isna(review.loc[0, "gap_sessions"])
    assert not review.loc[0, "break_candidate"]


# --- On a base ---


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """The universe base, with an unexplained jump of an IBOV member and a conflict."""
    store = DataStore.initialize(tmp_path_factory.mktemp("quality") / "data")
    write_portfolios(write_base(store))
    build_corporate_actions(store, ActionOverrides.none())
    build_adjustment_factors(store)
    build_universe(store, PeriodOverrides.none(), LiquiditySettings(lookback_months=1))
    path = store.curated("b3", "ex_sessions.parquet")
    ex = pd.read_parquet(path)
    extra = pd.DataFrame(
        [
            {
                "security_id": "BRVALE",
                "isin": "BRVALEACNOR0",
                "ticker": "VALE3",
                "session_date": DAY("2024-09-10"),
                "previous_session": DAY("2024-09-09"),
                "status": "unexplained_jump",
                "open_ratio": 3.0,
            },
            {
                "security_id": "BRFUND",
                "isin": "BRFUNDACNOR0",
                "ticker": "FUND11",
                "session_date": DAY("2024-04-10"),
                "previous_session": DAY("2024-04-09"),
                "status": "conflict",
                "open_ratio": 0.2,
            },
        ]
    )
    pd.concat([ex, extra], ignore_index=True).to_parquet(path, index=False)
    return store


def test_review_jumps_reads_the_ledger_and_the_members(built: DataStore) -> None:
    review = review_jumps(B3Dataset.open(built), ["IBOV"], "2024-09-02", 5)
    by = review.set_index("security_id")
    assert by.loc["BRVALE", ["member_at_jump", "reaches_study"]].tolist() == [True, True]
    assert by.loc["BRFUND", ["status", "member_at_jump", "reaches_study"]].tolist() == [
        "conflict",
        False,
        False,
    ]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [({"indices": []}, "at least one index"), ({"warmup": -1}, "must not be negative")],
)
def test_review_jumps_checks_its_arguments(
    built: DataStore, arguments: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        review_jumps(B3Dataset.open(built), **arguments)  # type: ignore[arg-type]


# --- Command line ---


def use_root(monkeypatch: pytest.MonkeyPatch, root: Path, tmp_path: Path) -> None:
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, str(root))
    monkeypatch.setattr(config_module, "default_config_path", lambda: tmp_path / "absent.toml")


def test_the_command_prints_counts_and_saves_every_row(
    built: DataStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use_root(monkeypatch, built.root, tmp_path)
    csv = tmp_path / "jumps.csv"
    arguments = ["--index", "IBOV", "--start", "2024-09-02", "--warmup", "5", "--csv", str(csv)]
    assert main(["data", "review", "jumps", *arguments]) == EXIT_OK
    out = capsys.readouterr().out
    assert "moves kept raw: 2 (1 conflict)" in out
    assert "members of IBOV at the move: 1" in out
    assert "reach a study of IBOV from 2024-09-02 with a warmup of 5: 1" in out
    assert "VALE3" in out and "FUND11" not in out
    assert f"saved: {csv}" in out
    assert len(pd.read_csv(csv)) == 2


def test_the_command_without_reaching_moves_prints_only_counts(
    built: DataStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use_root(monkeypatch, built.root, tmp_path)
    assert main(["data", "review", "jumps", "--index", "IBXX", "--start", "2030-01-01"]) == 0
    out = capsys.readouterr().out
    assert "reach a study of IBXX from 2030-01-01 with a warmup of 252: 0" in out
    assert "saved" not in out and "VALE3" not in out


def test_the_command_needs_a_built_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = DataStore.initialize(tmp_path / "empty").root
    use_root(monkeypatch, root, tmp_path)
    assert main(["data", "review", "jumps"]) == EXIT_USAGE
    assert "error:" in capsys.readouterr().err
