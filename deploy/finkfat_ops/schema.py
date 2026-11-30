"""Schema of the Postgres database, compared with an engine image (``fink-fat db status``).

The migrations are compiled into the engine image, so only an image can tell which ones are
missing from a database. It is asked in a throwaway container of the compute's compose
project, which holds the database URL: read-only, and the running stream is not touched.

Every function is pure.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from finkfat_ops import fink_config
from finkfat_ops.checks import Finding, Level
from finkfat_ops.deploy import REMOTE_DIR
from finkfat_ops.naming import Role
from finkfat_ops.runner import Command, CommandResult
from finkfat_ops.ssh import ssh_command

SCHEMA_TIMEOUT_S = 300.0
"""Longest read of the schema status."""


@dataclass(frozen=True)
class SchemaState:
    """A database's schema, as an engine image sees it.

    Attributes
    ----------
    version : int | None
        Last migration applied; ``None`` for an empty database.
    pending : Sequence[str]
        Migrations of the image that the database has not received.
    conflicts : Sequence[str]
        Why the image refuses the database (migrations it does not know, or that differ).
    """

    version: int | None
    pending: Sequence[str] = ()
    conflicts: Sequence[str] = ()

    @property
    def name(self) -> str:
        """Write the version, e.g. ``V1``."""
        return "empty" if self.version is None else f"V{self.version}"

    def describe(self) -> str:
        """Summarise the schema, e.g. ``schema V1 (up to date)``."""
        if self.conflicts:
            verdict = "conflict"
        elif self.pending:
            verdict = f"{len(self.pending)} pending"
        else:
            verdict = "up to date"
        return f"schema {self.name} ({verdict})"


def schema_script(tag: str | None = None) -> str:
    """Build the remote shell line running ``fink-fat db status --json`` on the compute.

    Parameters
    ----------
    tag : str | None
        Engine image asked; ``None`` for the one of the machine's ``.env``.
    """
    # The variable of the shell wins over the one of .env: same project, other image.
    image = f"FFAT_TAG={shlex.quote(tag)} " if tag is not None else ""
    return (
        f"cd {REMOTE_DIR} && {image}docker compose run --rm -T --no-deps "
        "stream db status --json < /dev/null"
    )


def schema_command(config: Path, tag: str) -> Command:
    """Compare the database schema with the migrations of the engine image ``tag``."""
    return ssh_command(config, Role.COMPUTE, (schema_script(tag),), timeout_s=SCHEMA_TIMEOUT_S)


def parse_schema(text: str) -> SchemaState | None:
    """Read ``fink-fat db status --json``; ``None`` if unreadable."""
    try:
        data = json.loads(text)
        version = data["version"]
        return SchemaState(
            None if version is None else int(version),
            tuple(map(str, data["pending"])),
            tuple(map(str, data["conflicts"])),
        )
    except (ValueError, KeyError, TypeError):
        return None


def schema_findings(tag: str, result: CommandResult) -> list[Finding]:
    """Decide whether the engine image ``tag`` may run on the database.

    Returns
    -------
    list[Finding]
        ERROR when the schema cannot be read, is ahead of the image (it would refuse to
        start), or has migrations to receive (they cannot be undone by a rollback).
    """
    if fink_config.UNKNOWN_SUBCOMMAND in result.stderr:
        return [
            Finding(
                Level.WARN,
                f"fink-fat {tag} has no `db status`: its migrations are not checked",
                "compare crates/fink-fat-sql/sql/migrations between the two versions",
            )
        ]
    state = parse_schema(result.stdout) if result.ok else None
    if state is None:
        detail = (result.stderr or result.stdout).strip() or f"exit status {result.returncode}"
        return [Finding(Level.ERROR, f"cannot read the database schema:\n{detail}")]
    if state.conflicts:
        return [conflict_finding(f"fink-fat {tag}", state)]
    if state.pending:
        return [
            Finding(
                Level.ERROR,
                f"fink-fat {tag} migrates the database ({', '.join(state.pending)}), "
                "which no rollback undoes",
                "follow the Migrations procedure of DEPLOYMENT.md (snapshot, then deploy)",
            )
        ]
    return [Finding(Level.OK, f"database schema {state.name}, no migration pending")]


def conflict_finding(image: str, state: SchemaState) -> Finding:
    """Report an image that refuses the database."""
    return Finding(
        Level.ERROR,
        f"{image} cannot run on this database: {'; '.join(state.conflicts)}",
        "run a version that knows these migrations, or restore the database",
    )
