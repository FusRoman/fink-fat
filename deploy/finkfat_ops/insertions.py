"""Rows inserted into the database since a snapshot (``ff-ops db restore``).

A restore takes the database back to its snapshot, and nothing sends again what was written
since: the stream delivers an observation once, and its nightly sync fails while one of them is
missing. ``ff-ops update`` therefore records Postgres' own insertion counters with the snapshot
it takes before a migration, and ``ff-ops db restore`` compares them with the current ones.

The counters are cumulative and survive a clean shutdown; a crash resets them, which shows as
a counter that went down: what was inserted is then unknown.

Everything is pure except :func:`read`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from finkfat_ops.deploy import POSTGRES_DB, POSTGRES_USER, compose_script
from finkfat_ops.naming import Role
from finkfat_ops.runner import Command, CommandError, Runner
from finkfat_ops.ssh import ssh_command

PROPERTY_PREFIX = "ffat_inserted_"
"""Start of the names of the snapshot properties holding the counters."""

REBUILT_TABLES = frozenset(
    {
        "branches",
        "branch_observations",
        "kf_state",
        # Dropped by migration V7, still present in databases and snapshots of
        # an older schema, so they stay listed.
        "kf_bank",
        "hypotheses",
        "branch_best_state",
        "lineage_status",
        "lineage_overview",
        "fink_fat_sync_state",
        "refinery_schema_history",
    }
)
"""Tables that a restore may lose: rebuilt every night, or bookkeeping, including those of
an older schema."""


def command(config: Path) -> Command:
    """Read the insertion counter of every table, on the db (pure)."""
    query = "SELECT relname, n_tup_ins FROM pg_stat_user_tables WHERE schemaname = 'public'"
    psql = (
        f"{compose_script('exec', '-T', 'postgres')} psql -U {POSTGRES_USER} "
        f'-d {POSTGRES_DB} -AtF "|" -c "{query}" < /dev/null'
    )
    return ssh_command(config, Role.DB, (psql,), timeout_s=60.0)


def parse(text: str) -> dict[str, int]:
    """Read the output of :func:`command`, without the :data:`REBUILT_TABLES` (pure)."""
    counters = {}
    for line in text.splitlines():
        table, _, count = line.strip().partition("|")
        if count.isdecimal() and table not in REBUILT_TABLES:
            counters[table] = int(count)
    return counters


def as_properties(counters: Mapping[str, int]) -> dict[str, str]:
    """Write counters as snapshot properties (pure)."""
    return {f"{PROPERTY_PREFIX}{table}": str(count) for table, count in counters.items()}


def from_properties(properties: Mapping[str, str]) -> dict[str, int]:
    """Read the counters recorded with a snapshot (pure); empty without any."""
    return {
        name.removeprefix(PROPERTY_PREFIX): int(value)
        for name, value in properties.items()
        if name.startswith(PROPERTY_PREFIX) and value.isdecimal()
    }


def since(before: Mapping[str, int], now: Mapping[str, int]) -> dict[str, int] | None:
    """Count the rows inserted into each table since ``before`` (pure).

    Returns
    -------
    dict[str, int] | None
        The tables that received rows; ``None`` when it cannot be known (no counter on either
        side, or counters reset in between).
    """
    if not before or not now:
        return None
    if any(now.get(table, 0) < count for table, count in before.items()):
        return None
    added = {table: count - before.get(table, 0) for table, count in now.items()}
    return {table: count for table, count in sorted(added.items()) if count}


def read(runner: Runner, config: Path) -> dict[str, int] | None:
    """Read the counters on the db (I/O); ``None`` when it does not answer."""
    try:
        result = runner.run(command(config), check=False)
    except CommandError:
        return None
    return (parse(result.stdout) or None) if result.ok else None
