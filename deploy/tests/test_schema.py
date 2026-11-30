"""Tests of finkfat_ops.schema (``fink-fat db status``)."""

from __future__ import annotations

import json
from pathlib import Path

from finkfat_ops.checks import Level
from finkfat_ops.runner import CommandResult
from finkfat_ops.schema import (
    SchemaState,
    parse_schema,
    schema_command,
    schema_findings,
    schema_script,
)

UP_TO_DATE = json.dumps({"version": 1, "applied": ["V1__a"], "pending": [], "conflicts": []})


def test_schema_decides_whether_the_image_may_run() -> None:
    (ok,) = schema_findings("v2", CommandResult(stdout=UP_TO_DATE))
    assert ok.level == Level.OK and "V1" in ok.message
    pending = {"version": 1, "applied": [], "pending": ["V2__b"], "conflicts": []}
    (migrates,) = schema_findings("v2", CommandResult(stdout=json.dumps(pending)))
    assert migrates.level == Level.ERROR and "V2__b" in migrates.message
    ahead = {"version": 2, "applied": [], "pending": [], "conflicts": ["V2__b is unknown"]}
    (conflict,) = schema_findings("v1", CommandResult(stdout=json.dumps(ahead)))
    assert conflict.level == Level.ERROR and "cannot run" in conflict.message
    old = CommandResult(returncode=2, stderr="error: unrecognized subcommand 'db'")
    assert schema_findings("v1", old)[0].level == Level.WARN
    down = CommandResult(returncode=1, stderr="connection refused")
    assert schema_findings("v2", down)[0].level == Level.ERROR
    assert schema_findings("v2", CommandResult(stdout="garbage"))[0].level == Level.ERROR


def test_schema_is_read_with_the_target_image() -> None:
    script = schema_command(Path("/c"), "v2").argv[-1]
    assert "FFAT_TAG=v2 docker compose run --rm -T --no-deps stream db status --json" in script


def test_schema_state_is_described() -> None:
    state = parse_schema(UP_TO_DATE)
    assert state == SchemaState(1) and state.describe() == "schema V1 (up to date)"
    assert SchemaState(1, ("V2__b",)).describe() == "schema V1 (1 pending)"
    assert SchemaState(2, (), ("V2__b",)).describe() == "schema V2 (conflict)"
    assert SchemaState(None, ("V1__a",)).describe() == "schema empty (1 pending)"
    assert parse_schema("") is None


def test_the_image_of_the_machine_is_asked_by_default() -> None:
    assert "FFAT_TAG" not in schema_script()
    assert "docker compose run --rm -T --no-deps stream db status --json" in schema_script()


def test_a_migration_is_announced_to_the_caller_that_handles_it() -> None:
    pending = {"version": 1, "pending": ["V2__b"], "conflicts": []}
    result = CommandResult(stdout=json.dumps(pending))
    (refused,) = schema_findings("v2", result)
    assert refused.level == Level.ERROR and refused.fix == "ff-ops update"
    (announced,) = schema_findings("v2", result, migrating=True)
    assert announced.level == Level.WARN and "V2__b" in announced.message
    # An empty database is created, not migrated: nothing to protect.
    empty = CommandResult(stdout=json.dumps({**pending, "version": None}))
    assert schema_findings("v2", empty)[0].level == Level.OK
