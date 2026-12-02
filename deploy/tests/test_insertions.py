"""Tests of finkfat_ops.insertions (rows written since a snapshot)."""

from __future__ import annotations

from pathlib import Path

from finkfat_ops import insertions
from finkfat_ops.runner import CommandResult, FakeRunner

CONFIG = Path("/c")


def test_counters_leave_out_what_is_rebuilt() -> None:
    text = "observations|120\nbranches|9\nmpc_submissions|2\nrefinery_schema_history|1\nnoise\n"
    assert insertions.parse(text) == {"observations": 120, "mpc_submissions": 2}


def test_counters_travel_in_the_snapshot_properties() -> None:
    counters = {"observations": 120, "mpc_submissions": 0}
    properties = insertions.as_properties(counters)
    assert insertions.from_properties({**properties, "other": "x"}) == counters


def test_rows_inserted_since() -> None:
    before = {"observations": 100, "mpc_submissions": 2}
    assert insertions.since(before, dict(before)) == {}
    now = {"observations": 130, "mpc_submissions": 2, "created_by_migration": 4}
    assert insertions.since(before, now) == {"created_by_migration": 4, "observations": 30}


def test_unknown_is_not_nothing() -> None:
    counters = {"observations": 100}
    assert insertions.since({}, counters) is None
    assert insertions.since(counters, {}) is None
    assert insertions.since(counters, {"observations": 3}) is None  # reset by a crash
    assert insertions.since(counters, {"other": 3}) is None  # table gone


def test_read_survives_an_unreachable_db() -> None:
    assert insertions.read(FakeRunner().on(["ssh"], CommandResult(returncode=255)), CONFIG) is None
    runner = FakeRunner().on(["ssh"], CommandResult(stdout="observations|1\n"))
    assert insertions.read(runner, CONFIG) == {"observations": 1}
