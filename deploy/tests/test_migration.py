"""Tests of finkfat_ops.migration and of ``ff-ops update`` when it migrates the database."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from machines import Machines, uploads
from typer.testing import CliRunner

from finkfat_ops import insertions
from finkfat_ops.checks import Level
from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.deploy import DeployContext, health_checks
from finkfat_ops.fink_config import history_command
from finkfat_ops.migration import (
    MigrationError,
    RestorePoint,
    migrate_command,
    migrate_database,
    premigrate_name,
    quota_findings,
    stop_postgres_command,
    stop_stream_command,
    take_snapshot,
)
from finkfat_ops.naming import Role
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.runner import CommandResult, FakeRunner
from finkfat_ops.schema import schema_command
from finkfat_ops.upgrade import start_command
from finkfat_ops.volume import SNAPSHOT_ATTEMPTS, Quota, SnapshotInfo, premigrate_target

CONFIG = Path("/c")
OS = ["openstack", "--os-cloud", "test-cloud"]
CREATE = [*OS, "--os-volume-api-version", "3.66", "volume", "snapshot", "create"]
SHOW = [*OS, "volume", "snapshot", "show", "s1"]
POINT = RestorePoint(OpenStackCli("test-cloud"), "v1", "ffat-prod-premigrate-v2.0.0-x")
UP_TO_DATE = {"version": 2, "applied": [], "pending": [], "conflicts": []}
PENDING = {"version": 1, "applied": [], "pending": ["V2__b"], "conflicts": []}
AHEAD = {"version": 2, "applied": [], "pending": [], "conflicts": ["V2__b is unknown"]}


def _json(data: object) -> CommandResult:
    return CommandResult(stdout=json.dumps(data))


# -------------------------------------------------------------------------------- names


def test_the_name_tells_the_version_and_is_recognised() -> None:
    name = premigrate_name("prod", "v1.2.0-rc1", datetime(2026, 12, 1, 9, 30, tzinfo=UTC))
    assert name == "ffat-prod-premigrate-v1.2.0-rc1-20261201T093000Z"
    info = SnapshotInfo("s", name, "available", 500, "", "v1", Role.DB)
    assert premigrate_target("prod", info) == "v1.2.0-rc1"


def test_quota_is_checked_for_the_count_and_the_size() -> None:
    room = [Quota("snapshots", 20, 7), Quota("gigabytes", 1000, 100), Quota("volumes", 1, 1)]
    (ok,) = quota_findings(room, 500)
    assert ok.level == Level.OK and "7/20" in ok.message
    full = quota_findings([Quota("snapshots", 20, 20), Quota("gigabytes", 1000, 900)], 500)
    assert [f.level for f in full] == [Level.ERROR, Level.ERROR]
    assert quota_findings([], 500)[0].level == Level.OK


def test_postgres_must_have_shut_down_cleanly() -> None:
    script = stop_postgres_command(CONFIG).argv[-1]
    assert "docker compose stop postgres" in script
    assert "{{.State.ExitCode}}" in script and "= 0" in script


# ----------------------------------------------------------------------------- snapshot


def test_snapshot_is_waited_for() -> None:
    slept: list[float] = []
    runner = (
        FakeRunner()
        .on(CREATE, _json({"id": "s1", "status": "creating"}))
        .on(SHOW, _json({"status": "creating"}), times=2)
        .on(SHOW, _json({"status": "available"}))
    )
    assert take_snapshot(runner, POINT, {"observations": 5}, slept.append) == "s1"
    assert len(slept) == 3
    create = runner.calls[0].argv
    assert create[create.index("--property") + 1] == "ffat_inserted_observations=5"


@pytest.mark.parametrize(("status", "reads"), [("error", 1), ("creating", SNAPSHOT_ATTEMPTS)])
def test_a_snapshot_that_is_not_usable_is_an_error(status: str, reads: int) -> None:
    runner = (
        FakeRunner()
        .on(CREATE, _json({"id": "s1", "status": "creating"}))
        .on(SHOW, _json({"status": status}))
    )
    with pytest.raises(MigrationError, match=status):
        take_snapshot(runner, POINT, {}, lambda _: None)
    assert len(runner.calls) == 1 + reads


def test_a_snapshot_without_id_is_an_error() -> None:
    with pytest.raises(MigrationError, match="no ID"):
        take_snapshot(FakeRunner().on(CREATE, CommandResult()), POINT, {}, lambda _: None)


# ---------------------------------------------------------------------------- migration


def _context(deploy_dir: Path, runner: FakeRunner) -> DeployContext:
    paths = DeployPaths(deploy_dir)
    return DeployContext(
        deployment=load_deployment(paths),
        paths=paths,
        ssh_config=CONFIG,
        runner=runner,
        tag="v2.0.0",
        now=lambda: datetime(2026, 12, 1, tzinfo=UTC),
        echo=lambda _: None,
    )


def _cloud(runner: FakeRunner) -> FakeRunner:
    return runner.on(CREATE, _json({"id": "s1", "status": "available"}))


def _steps(deploy_dir: Path, runner: FakeRunner) -> list[str]:
    """Name the steps that were run, in order."""
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    (ready,) = health_checks(Role.DB)
    names = {
        stop_stream_command(CONFIG).argv: "stop stream",
        stop_postgres_command(CONFIG).argv: "stop postgres",
        start_command(CONFIG, Role.DB, infra).argv: "start db",
        start_command(CONFIG, Role.COMPUTE, infra).argv: "start compute",
        insertions.command(CONFIG).argv: "counters",
        migrate_command(CONFIG, "v2.0.0").argv: "migrate",
        schema_command(CONFIG, "v2.0.0").argv: "read schema",
    }
    steps = []
    for call in runner.calls:
        if call.argv[: len(CREATE)] == tuple(CREATE):
            steps.append("snapshot")
        elif call.argv[-1] in ready.command:
            steps.append("check db")
        else:
            steps.append(names[call.argv])
    return steps


BEFORE = ["stop stream", "counters", "stop postgres", "snapshot", "start db", "check db"]
RECOVERY = ["start db", "start compute"]


def test_the_snapshot_is_taken_between_the_stop_and_the_migration(deploy_dir: Path) -> None:
    runner = _cloud(FakeRunner()).on(schema_command(CONFIG, "v2.0.0").argv, _json(UP_TO_DATE))
    runner.on(["ssh"], CommandResult())
    migrate_database(_context(deploy_dir, runner), "v2.0.0", POINT, lambda _: None)
    assert _steps(deploy_dir, runner) == [*BEFORE, "migrate", "read schema"]


@pytest.mark.parametrize(
    ("failing", "done"),
    [
        (stop_stream_command(CONFIG).argv, BEFORE[:1]),
        (stop_postgres_command(CONFIG).argv, BEFORE[:3]),
        (CREATE, BEFORE[:4]),
    ],
)
def test_a_failure_before_the_migration_starts_everything_again(
    deploy_dir: Path, failing: list[str], done: list[str]
) -> None:
    runner = FakeRunner().on(failing, CommandResult(returncode=1, stderr="boom"))
    _cloud(runner).on(["ssh"], CommandResult())
    with pytest.raises(MigrationError, match="boom"):
        migrate_database(_context(deploy_dir, runner), "v2.0.0", POINT, lambda _: None)
    assert _steps(deploy_dir, runner) == [*done, *RECOVERY]


def test_an_interruption_starts_everything_again(deploy_dir: Path) -> None:
    runner = FakeRunner().on(CREATE, _json({"id": "s1", "status": "creating"}))
    runner.on(["ssh"], CommandResult())

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        migrate_database(_context(deploy_dir, runner), "v2.0.0", POINT, interrupt)
    assert _steps(deploy_dir, runner) == [*BEFORE[:4], *RECOVERY]


@pytest.mark.parametrize(
    ("schema", "message"),
    [(_json(PENDING), "syntax error"), (CommandResult(returncode=1), "cannot read the schema")],
)
def test_a_failed_migration_starts_the_previous_version(
    deploy_dir: Path, schema: CommandResult, message: str
) -> None:
    failed = CommandResult(returncode=1, stderr="syntax error")
    runner = _cloud(FakeRunner()).on(migrate_command(CONFIG, "v2.0.0").argv, failed)
    runner.on(schema_command(CONFIG, "v2.0.0").argv, schema).on(["ssh"], CommandResult())
    with pytest.raises(MigrationError, match=message):
        migrate_database(_context(deploy_dir, runner), "v2.0.0", POINT, lambda _: None)
    assert _steps(deploy_dir, runner) == [*BEFORE, "migrate", "read schema", *RECOVERY]


def test_the_schema_decides_not_the_connection(deploy_dir: Path) -> None:
    lost = CommandResult(returncode=255, stderr="connection lost")
    runner = _cloud(FakeRunner()).on(migrate_command(CONFIG, "v2.0.0").argv, lost)
    runner.on(schema_command(CONFIG, "v2.0.0").argv, _json(UP_TO_DATE)).on(["ssh"], CommandResult())
    migrate_database(_context(deploy_dir, runner), "v2.0.0", POINT, lambda _: None)
    assert _steps(deploy_dir, runner)[-1] == "read schema"


# ----------------------------------------------------------------------------- ff-ops update


def _runner(machines: Machines, *failing: Role, snapshots: int = 7) -> FakeRunner:
    """Machines whose database waits for V2, and the cloud holding its volume."""
    runner = machines.runner()
    volume = {"ID": "v1", "Name": "ffat-prod-vol-pgdata", "Status": "in-use", "Size": 500}
    quota = [{"Resource": "snapshots", "Limit": 20, "In Use": snapshots, "Reserved": 0}]
    new = schema_command(machines.config, "v2.0.0").argv
    first = FakeRunner()
    for role in failing:
        check = health_checks(role)[0]  # the first failing is enough
        first.on(machines.ssh(role, *check.command), CommandResult(returncode=1), times=1)
    for role in Role:
        first.on(history_command(machines.config, role).argv, CommandResult())
    (
        _cloud(first)
        .on([*OS, "token"], _json({"project_id": "p1"}))
        .on([*OS, "project", "show"], _json({"id": "p1", "name": "test-project"}))
        .on([*OS, "volume", "list"], _json([volume]))
        .on([*OS, "quota", "show"], _json(quota))
        .on(new, _json(PENDING), times=1)
        .on(new, _json(UP_TO_DATE))
        .on(schema_command(machines.config, "v0.9.0").argv, _json(AHEAD))
    )
    runner.responses[:0] = first.responses
    return runner


def _update(machines: Machines, runner: FakeRunner, *, accept: bool = True):
    context = AppContext(
        paths=DeployPaths(machines.dir),
        runner=runner,
        openstack_binary="openstack",
        confirm=lambda _: accept,
        sleep=lambda _: None,
    )
    args = ["update", "compute", "explorer", "--tag", "v2.0.0"]
    return CliRunner().invoke(app, args, obj=context)


def _index(runner: FakeRunner, text: str) -> int:
    return next(i for i, c in enumerate(runner.calls) if text in " ".join(c.argv))


def test_update_migrates_before_deploying(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    result = _update(machines, runner)
    assert result.exit_code == 0, result.output
    assert "migrates the database (V2__b)" in result.output and "7/20" in result.output
    order = ["stop stream", "stop postgres", "snapshot create", "db migrate", "tar -xzpf"]
    indexes = [_index(runner, text) for text in order]
    assert indexes == sorted(indexes)
    assert list(uploads(runner)) == ["ffat-compute", "ffat-explorer"]
    create = runner.calls[_index(runner, "snapshot create")].argv
    assert create[create.index("--volume") + 1] == "v1"


@pytest.mark.parametrize(("accept", "snapshots"), [(False, 7), (True, 20)])
def test_update_stops_nothing_before_the_agreement(
    deploy_dir: Path, accept: bool, snapshots: int
) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines, snapshots=snapshots)
    assert _update(machines, runner, accept=accept).exit_code == 1
    assert not any("compose stop" in c.argv[-1] for c in runner.calls)
    assert uploads(runner) == {}


def test_a_failed_snapshot_deploys_nothing(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    refused = FakeRunner().on(CREATE, CommandResult(returncode=1, stderr="quota exceeded"))
    runner.responses[:0] = refused.responses
    result = _update(machines, runner)
    assert result.exit_code == 1 and "quota exceeded" in result.output
    assert "postgres accepts connections" in result.output  # started again, and checked
    assert uploads(runner) == {} and not any("db migrate" in c.argv[-1] for c in runner.calls)


def test_the_compute_is_not_undone_after_a_migration(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines, Role.COMPUTE)
    result = _update(machines, runner)
    output = " ".join(result.output.split())
    assert result.exit_code == 1
    assert "v0.9.0 cannot run on this database any more" in output
    assert "no version to go back to" in output
    assert "db restore ffat-prod-premigrate-v2.0.0-" in output
    sent = [c.argv[7] for c in runner.calls if "tar -xzpf" in c.argv[-1]]
    assert sent == ["ffat-compute"]


def test_the_explorer_still_goes_back_after_a_migration(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines, Role.EXPLORER)
    result = _update(machines, runner)
    assert result.exit_code == 1
    assert "explorer failed and went back to v0.9.0" in " ".join(result.output.split())


def test_no_migration_without_a_version_to_go_back_to(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.fail(Role.COMPUTE, "v2.0.0")
    runner = _runner(machines)
    result = _update(machines, runner)
    assert result.exit_code == 1 and "no working version" in " ".join(result.output.split())
    assert not any("compose stop" in c.argv[-1] for c in runner.calls)


def test_deploy_refuses_to_migrate(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    result = machines.ff_ops(runner, "deploy", "compute", "--tag", "v2.0.0")
    assert result.exit_code == 1 and "needs a snapshot first" in result.output
    assert uploads(runner) == {}
