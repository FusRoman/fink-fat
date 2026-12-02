"""Tests of finkfat_ops.extend and of ``ff-ops volume extend``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from finkfat_ops import migration, upgrade, vm
from finkfat_ops.checks import Level
from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.extend import (
    GIB,
    NOT_MOUNTED_EXIT,
    NOT_SEEN_EXIT,
    ExtendError,
    Extension,
    SizeNotSeenError,
    grow_command,
    plan_extension,
    power_cycle,
    quota_findings,
)
from finkfat_ops.heat.storage import DataVolume
from finkfat_ops.naming import Role
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.runner import Command, CommandError, CommandResult, FakeRunner
from finkfat_ops.services import stopped_first
from finkfat_ops.volume import Quota, VolumeInfo

PGDATA = DataVolume(Role.DB, "vol_pgdata", "ffat-prod-vol-pgdata", 800)
VOLUME_ID = "0123456789abcdefghij-rest-of-the-id"


def _info(size_gb: int = 500, status: str = "in-use") -> VolumeInfo:
    return VolumeInfo(VOLUME_ID, PGDATA.name, status, size_gb)


# ------------------------------------------------------------------------------- plan


def test_a_larger_size_is_planned() -> None:
    extension = plan_extension(PGDATA, _info(), "/srv/pgdata")
    assert (extension.current_gb, extension.target_gb) == (500, 800)
    assert extension.grows and extension.attached


def test_a_volume_already_at_size_only_needs_its_filesystem() -> None:
    extension = plan_extension(PGDATA, _info(800, "available"), "/srv/pgdata")
    assert not extension.grows and not extension.attached


def test_a_volume_never_shrinks() -> None:
    with pytest.raises(ExtendError, match="cannot shrink; raise size_gb to 900"):
        plan_extension(PGDATA, _info(900), "/srv/pgdata")


@pytest.mark.parametrize(
    ("status", "message"),
    [("extending", "wait until it is in-use or available"), ("error_extending", "support")],
)
def test_a_busy_or_broken_volume_is_left_alone(status: str, message: str) -> None:
    with pytest.raises(ExtendError, match=message):
        plan_extension(PGDATA, _info(status=status), "/srv/pgdata")


# ------------------------------------------------------------------------------ quotas


def _extension(current_gb: int = 500) -> Extension:
    return Extension(PGDATA, VOLUME_ID, current_gb, "in-use", "/srv/pgdata")


def test_the_snapshot_counts_in_the_quota() -> None:
    quotas = [Quota("gigabytes", 1000, 300), Quota("snapshots", 10, 2)]
    # 300 GB more + a snapshot of 500 GB: 1100 > 1000.
    (finding,) = quota_findings(quotas, _extension(), snapshot=True)
    assert finding.level == Level.ERROR
    assert "gigabytes quota 300/1000, 800 needed" in finding.message
    assert "--prune" in finding.fix
    (finding,) = quota_findings(quotas, _extension(), snapshot=False)
    assert finding.level == Level.OK
    assert "room for 300 GB (300/1000 GB used)" in finding.message
    (finding,) = quota_findings([Quota("gigabytes", 10000, 300)], _extension(), snapshot=True)
    assert "room for 300 GB + a snapshot of 500 GB" in finding.message


def test_an_unknown_quota_is_left_to_the_cloud() -> None:
    (finding,) = quota_findings([], _extension(), snapshot=True)
    assert finding.level == Level.OK
    assert "quota unknown" in finding.message


# ------------------------------------------------------------------------- filesystem


def test_the_filesystem_is_grown_only_where_expected() -> None:
    script = grow_command(Path("/c"), _extension()).argv[-1]
    device = "/dev/disk/by-id/virtio-0123456789abcdefghij"
    assert f"blockdev --getsize64 {device}" in script
    assert f"-ge {800 * GIB} ]" in script  # waits for the size the VM sees
    assert "findmnt -n -o SOURCE /srv/pgdata" in script
    assert f"sudo resize2fs {device}" in script
    assert f"exit {NOT_SEEN_EXIT}" in script and f"exit {NOT_MOUNTED_EXIT}" in script
    assert "ffat-db" in grow_command(Path("/c"), _extension()).argv


# ---------------------------------------------------------------------- the command


@dataclass
class Cloud:
    """A project holding the database volume, and its VM."""

    deploy_dir: Path
    size_gb: int = 500
    status: str = "in-use"
    seen_by_vm: bool = True
    extension_fails: bool = False
    quotas: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"Resource": "gigabytes", "Limit": 100000, "In Use": 1000, "Reserved": 0},
            {"Resource": "snapshots", "Limit": 20, "In Use": 7, "Reserved": 0},
        ]
    )
    calls: list[Command] = field(default_factory=list)

    def __post_init__(self) -> None:
        (self.deploy_dir / ".state").mkdir(exist_ok=True)
        (self.deploy_dir / ".state" / "ssh_config").write_text("Host x\n", encoding="utf-8")
        self.want(800)

    def want(self, size_gb: int) -> None:
        """Set the size_gb of the database volume in infra.yaml."""
        path = self.deploy_dir / "infra.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["roles"]["db"]["volume"]["size_gb"] = size_gb
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

    def run(self, command: Command, *, check: bool = True) -> CommandResult:
        self.calls.append(command)
        if command.argv[0] == "openstack":
            result = self._openstack(list(command.argv[3:]))
        else:
            result = self._machine(command.argv[-1])
        if check and not result.ok:
            raise CommandError(command, result.stderr, result)
        return result

    def _openstack(self, args: list[str]) -> CommandResult:  # noqa: PLR0911
        if args[0] == "--os-volume-api-version":
            args = args[2:]
        if args[:2] == ["token", "issue"]:
            return _json({"project_id": "p1"})
        if args[:2] == ["project", "show"]:
            return _json({"id": "p1", "name": "test-project"})
        if args[:2] == ["volume", "list"]:
            volume = {"ID": VOLUME_ID, "Name": PGDATA.name, "Status": self.status}
            return _json([{**volume, "Size": self.size_gb}])
        if args[:2] == ["quota", "show"]:
            return _json(self.quotas)
        if args[:3] == ["volume", "snapshot", "create"]:
            return _json({"id": "s1", "status": "available"})
        if args[:2] == ["volume", "set"]:
            if self.extension_fails:
                self.status = "error_extending"
            else:
                self.size_gb = int(args[args.index("--size") + 1])
            return CommandResult()
        if args[:2] == ["volume", "show"]:
            return _json({"id": VOLUME_ID, "status": self.status, "size": self.size_gb})
        raise AssertionError(args)

    def _machine(self, script: str) -> CommandResult:
        if "resize2fs" not in script:
            raise AssertionError(script)
        if not self.seen_by_vm:
            return CommandResult(returncode=NOT_SEEN_EXIT, stderr="the machine sees 1 bytes")
        return CommandResult(stdout=f" {self.size_gb}G 10G {self.size_gb - 10}G 2%\n")

    def extend(self, *options: str, answer: bool = True):
        context = AppContext(
            paths=DeployPaths(self.deploy_dir),
            runner=self,
            openstack_binary="openstack",
            confirm=lambda _: answer,
            sleep=lambda _: None,
        )
        return CliRunner().invoke(app, ["volume", "extend", "db", *options], obj=context)

    def ran(self, text: str) -> bool:
        return any(text in " ".join(c.argv) for c in self.calls)

    def index(self, text: str) -> int:
        return next(i for i, c in enumerate(self.calls) if text in " ".join(c.argv))


def _json(data: object) -> CommandResult:
    return CommandResult(stdout=json.dumps(data))


@pytest.fixture
def cloud(deploy_dir: Path) -> Cloud:
    return Cloud(deploy_dir)


def test_the_volume_grows_after_a_snapshot_while_attached(cloud: Cloud) -> None:
    result = cloud.extend()
    assert result.exit_code == 0, result.output
    assert cloud.size_gb == 800
    order = ["snapshot create", "volume set --size 800", "volume show", "resize2fs"]
    indexes = [cloud.index(text) for text in order]
    assert indexes == sorted(indexes)
    assert cloud.ran("--os-volume-api-version 3.42 volume set")
    assert "/srv/pgdata: 800G 10G 790G 2%" in result.output
    assert not cloud.ran("compose stop")  # nothing is stopped


def test_running_it_again_only_grows_the_filesystem(cloud: Cloud) -> None:
    cloud.size_gb = 800
    result = cloud.extend()
    assert result.exit_code == 0, result.output
    assert "already 800 GB" in result.output
    assert not cloud.ran("snapshot create") and not cloud.ran("volume set")
    assert cloud.ran("resize2fs")


def test_without_snapshot(cloud: Cloud) -> None:
    assert cloud.extend("--no-snapshot").exit_code == 0
    assert not cloud.ran("snapshot create")
    assert cloud.size_gb == 800


def test_a_refusal_changes_nothing(cloud: Cloud) -> None:
    result = cloud.extend(answer=False)
    assert result.exit_code == 1
    assert "cancelled" in result.output
    assert not cloud.ran("snapshot create") and not cloud.ran("volume set")


def test_a_smaller_size_is_refused_before_anything(cloud: Cloud) -> None:
    cloud.want(400)
    result = cloud.extend()
    assert result.exit_code == 1
    assert "cannot shrink" in result.output
    assert not cloud.ran("quota show") and not cloud.ran("volume set")


def test_no_room_is_refused_before_the_snapshot(cloud: Cloud) -> None:
    cloud.quotas[0]["In Use"] = 99900
    result = cloud.extend()
    assert result.exit_code == 1
    assert "not enough quota" in result.output
    assert not cloud.ran("snapshot create")


def test_a_failed_extension_says_who_can_repair_it(cloud: Cloud) -> None:
    cloud.extension_fails = True
    result = cloud.extend("--yes")
    assert result.exit_code == 1
    assert "Cinder could not extend" in result.output
    assert not cloud.ran("resize2fs")


def test_a_vm_that_does_not_see_the_size_points_to_the_power_cycle(cloud: Cloud) -> None:
    cloud.seen_by_vm = False
    result = cloud.extend()
    assert result.exit_code == 1
    assert "--power-cycle" in result.output
    assert "(and of compute)" in result.output  # the stream stops too, for the database
    assert cloud.size_gb == 800  # Cinder's part is done: running it again only grows
    assert not cloud.ran("server stop")


def test_a_detached_volume_is_grown_at_the_next_run(cloud: Cloud) -> None:
    cloud.status = "available"
    result = cloud.extend()
    assert result.exit_code == 0, result.output
    assert cloud.size_gb == 800
    assert not cloud.ran("resize2fs")
    assert "not attached" in result.output


def test_dry_run_is_refused(cloud: Cloud) -> None:
    context = AppContext(
        paths=DeployPaths(cloud.deploy_dir),
        runner=cloud,
        dry_run=True,
        openstack_binary="openstack",
    )
    result = CliRunner().invoke(app, ["volume", "extend", "db"], obj=context)
    assert result.exit_code == 1
    assert cloud.calls == []


# ---------------------------------------------------------------------------- power cycle

CONFIG = Path("/c")
CLI = OpenStackCli(cloud="test-cloud", binary="openstack")


def test_only_the_database_stops_another_machine_first() -> None:
    assert stopped_first(Role.DB) == (Role.COMPUTE,)
    assert stopped_first(Role.COMPUTE) == ()


def _cycling(*, grown: CommandResult) -> FakeRunner:
    show = vm.show_command(CLI, "prod", Role.DB).argv
    boot = upgrade.boot_id_command(CONFIG, Role.DB).argv
    return (
        FakeRunner()
        .on(boot, CommandResult(stdout="old\n"), times=1)
        .on(boot, CommandResult(stdout="new\n"))
        .on(show, CommandResult(stdout='{"status": "SHUTOFF"}'), times=1)
        .on(show, CommandResult(stdout='{"status": "ACTIVE"}'))
        .on(grow_command(CONFIG, _extension()).argv, grown)
        .on(["ssh"], CommandResult())
        .on(["openstack"], CommandResult())
    )


def _cycle(deploy_dir: Path, runner: FakeRunner) -> str:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    return power_cycle(
        runner, CLI, CONFIG, _extension(), infra, echo=lambda _: None, sleep=lambda _: None
    )


def _texts(runner: FakeRunner) -> list[str]:
    return [" ".join(call.argv) for call in runner.calls]


def _at(texts: list[str], part: str, start: int = 0) -> int:
    return next(i for i, text in enumerate(texts) if i >= start and part in text)


def test_the_vm_is_cycled_with_its_services_stopped_cleanly(deploy_dir: Path) -> None:
    runner = _cycling(grown=CommandResult(stdout=" 800G 10G 790G 2%\n"))
    assert _cycle(deploy_dir, runner) == "800G 10G 790G 2%"
    texts = _texts(runner)
    stop_stream = " ".join(migration.stop_stream_command(CONFIG).argv)
    stop_postgres = " ".join(migration.stop_postgres_command(CONFIG).argv)
    up_db = _at(texts, "docker compose up -d", _at(texts, "resize2fs"))
    order = [
        texts.index(stop_stream),
        texts.index(stop_postgres),
        _at(texts, "docker compose stop", texts.index(stop_postgres) + 1),
        _at(texts, "server stop"),
        _at(texts, "server start"),
        _at(texts, "resize2fs"),
        up_db,
        _at(texts, "docker compose up -d", up_db + 1),
    ]
    assert order == sorted(order)
    assert "ffat-db" in texts[up_db] and "ffat-compute" in texts[order[-1]]


def test_everything_is_started_again_when_the_cycle_fails(deploy_dir: Path) -> None:
    runner = _cycling(grown=CommandResult(returncode=NOT_SEEN_EXIT, stderr="still small"))
    with pytest.raises(SizeNotSeenError):
        _cycle(deploy_dir, runner)
    texts = _texts(runner)
    failed = _at(texts, "resize2fs")
    assert _at(texts, "server start", failed) > failed  # in case the VM stayed off
    started = [t for t in texts[failed:] if "docker compose up -d" in t]
    assert ["ffat-db" in started[0], "ffat-compute" in started[1]] == [True, True]


def test_the_server_status_is_read_from_nova() -> None:
    assert vm.parse_status({"status": "SHUTOFF"}) == "SHUTOFF"
    assert vm.parse_status(None) == ""
    assert vm.show_command(CLI, "prod", Role.DB).argv[-3:] == ("ffat-prod-db", "-f", "json")
