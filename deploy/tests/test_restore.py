"""Tests of finkfat_ops.restore and of ``ff-ops db restore``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from machines import Machines, uploads
from typer.testing import CliRunner

from finkfat_ops import infra, insertions
from finkfat_ops.access import AccessState
from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.deploy import health_checks, pack_files
from finkfat_ops.fink_config import fetch_command, history_command
from finkfat_ops.heat.servers import NET_OUTPUTS
from finkfat_ops.heat.storage import Adoption, data_volumes
from finkfat_ops.naming import Role, Stack
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.restore import (
    RestoreError,
    Stage,
    choose_snapshot,
    mount_command,
    next_stage,
    unmount_command,
)
from finkfat_ops.runner import Command, CommandError, CommandResult
from finkfat_ops.schema import schema_command
from finkfat_ops.volume import SnapshotInfo, VolumeDetail

CONFIG = Path("/c")
OLD = VolumeDetail("old-volume-id-0000000", "ffat-prod-vol-pgdata", "in-use")
NEW = VolumeDetail("new-volume-id-0000000", "ffat-prod-vol-pgdata-restoring", "available", "s1")
NAME = "ffat-prod-premigrate-v2.0.0-20261201T093000Z"


# ------------------------------------------------------------------------------ stages


def _stage(**changes: Any) -> Stage:
    values = {"in_use": OLD, "named": OLD, "restoring": None, "mounted": True} | changes
    return next_stage("s1", **values).stage


def test_every_interruption_is_recognised() -> None:
    renamed = VolumeDetail(OLD.id, "ffat-prod-vol-pgdata-replaced-x", "in-use")
    named = VolumeDetail(NEW.id, OLD.name, "available", "s1")
    assert _stage() == Stage.CREATE
    assert _stage(restoring=NEW) == Stage.SWAP
    assert _stage(in_use=renamed, named=None, restoring=NEW) == Stage.SWAP
    assert _stage(in_use=renamed, named=named, mounted=False) == Stage.STACKS
    assert _stage(in_use=named, named=named, mounted=False) == Stage.MOUNT
    # Finished: asking again is another restore.
    assert _stage(in_use=named, named=named, mounted=True) == Stage.CREATE


@pytest.mark.parametrize(
    "changes",
    [
        {"restoring": VolumeDetail("x", "tmp", "available", "other")},
        {"named": VolumeDetail("x", OLD.name, "available", "other")},
        {"named": VolumeDetail("x", OLD.name, "available")},
        {"named": None},
        {"named": VolumeDetail("x", OLD.name, "available", "s1"), "restoring": NEW},
    ],
)
def test_another_restore_is_never_guessed(changes: dict[str, Any]) -> None:
    with pytest.raises(RestoreError):
        _stage(**changes)


def _snapshot(name: str = NAME, role: Role = Role.DB, status: str = "available") -> SnapshotInfo:
    return SnapshotInfo(f"id-{name}", name, status, 500, "", "v1", role)


def test_only_usable_snapshots_of_the_database_are_accepted() -> None:
    good = _snapshot()
    assert choose_snapshot([good, _snapshot("other")], NAME) is good
    assert choose_snapshot([good], f"id-{NAME}") is good
    for bad in (_snapshot(role=Role.COMPUTE), _snapshot(status="error"), _snapshot("other")):
        with pytest.raises(RestoreError, match="no usable snapshot"):
            choose_snapshot([bad], NAME)
    with pytest.raises(RestoreError, match="give the ID"):
        choose_snapshot([good, good], NAME)


def test_a_blank_disk_is_never_handed_to_the_mount_script() -> None:
    script = mount_command(CONFIG, "0123456789abcdef0123-tail", "/srv/pgdata").argv[-1]
    assert "/dev/disk/by-id/virtio-0123456789abcdef0123" in script and "tail;" not in script
    assert script.index("blkid") < script.index("ffat-mount-volume")
    assert script.index("/etc/fstab") < script.index("ffat-mount-volume")


def test_unmounting_twice_is_harmless_and_fstab_is_cleaned() -> None:
    script = unmount_command(CONFIG, "/srv/pgdata").argv[-1]
    assert "! mountpoint -q /srv/pgdata ||" in script
    assert "sed -i '\\#^[^ ]* /srv/pgdata #d' /etc/fstab" in script


# ------------------------------------------------------------------------- a fake cloud


@dataclass
class Cloud:
    """Machines and an OpenStack project whose state follows the commands received."""

    machines: Machines
    volumes: dict[str, dict[str, str]] = field(
        default_factory=lambda: {OLD.id: {"name": OLD.name, "status": "in-use", "snapshot_id": ""}}
    )
    parameters: dict[str, dict[str, str]] = field(default_factory=dict)
    counters: dict[str, str] = field(default_factory=lambda: {"observations": "100"})
    inserted: str = "observations|100\n"
    schema: dict[str, int] = field(default_factory=lambda: {"v0.9.0": 1})
    mounted: str = OLD.id
    failing: str = ""
    replaced: list[str] = field(default_factory=lambda: ["attach_db"])
    user_data_in_place: bool = True
    calls: list[Command] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.deployment = load_deployment(DeployPaths(self.machines.dir))
        volumes = data_volumes(self.deployment.infra)
        self.data = next(v for v in volumes if v.role == Role.DB)
        self.other = next(v for v in volumes if v.role == Role.COMPUTE)
        self.volumes["engine"] = {"name": self.other.name, "status": "in-use", "snapshot_id": ""}
        self.parameters.setdefault("storage", {self.data.parameter: "", self.other.parameter: ""})
        self.parameters.setdefault(
            "servers", {**_net_outputs(), self.data.output: OLD.id, self.other.output: "engine"}
        )

    # ------------------------------------------------------------------------- answers

    def run(self, command: Command, *, check: bool = True) -> CommandResult:
        self.calls.append(command)
        text = " ".join(command.argv)
        if self.failing and self.failing in text:
            result = CommandResult(returncode=1, stderr="boom")
        elif command.argv[0] == "openstack":
            result = self._openstack(list(command.argv[3:]))
        else:
            result = self._machine(command, text)
        if check and not result.ok:
            raise CommandError(command, result.stderr, result)
        return result

    def _openstack(self, args: list[str]) -> CommandResult:  # noqa: PLR0911
        if args[:2] == ["token", "issue"]:
            return _json({"project_id": "p1"})
        if args[:2] == ["project", "show"]:
            return _json({"id": "p1", "name": "test-project"})
        if args[:3] == ["volume", "snapshot", "list"]:
            return _json([] if args[5] != OLD.id else [self._snapshot()])
        if args[:2] == ["volume", "list"]:
            wanted = args[3] if "--name" in args else None
            return _json(
                [
                    {"ID": i, "Name": v["name"], "Status": v["status"], "Size": 500}
                    for i, v in self.volumes.items()
                    if wanted in (None, v["name"])
                ]
            )
        if args[:2] == ["volume", "show"]:
            return _json({"id": args[2], **self.volumes[args[2]]})
        if args[:2] == ["volume", "create"]:
            created = {"name": args[-3], "status": "available", "snapshot_id": "s1"}
            self.volumes[NEW.id] = created
            return _json({"id": NEW.id, **created, "status": "creating"})
        if args[:2] == ["volume", "set"]:
            self.volumes[args[-1]]["name"] = args[-2]
            return CommandResult()
        if args[0] == "stack":
            return self._stack(args)
        if args[:3] == ["orchestration", "resource", "type"]:
            properties = {"user_data": {"update_allowed": self.user_data_in_place}}
            return _json({"properties": json.dumps(properties)})
        raise AssertionError(args)

    def _snapshot(self) -> dict[str, Any]:
        properties = {f"ffat_inserted_{k}": v for k, v in self.counters.items()}
        return {
            "ID": "s1", "Name": NAME, "Status": "available", "Size": 500,
            "Created At": "2026-12-01T09:30:00", "Volume": OLD.id, "Properties": properties,
        }  # fmt: skip

    def _stack(self, args: list[str]) -> CommandResult:
        name = next(a for a in args if a.startswith("ffat-prod-")).removeprefix("ffat-prod-")
        if args[1] == "show":
            outputs = self._outputs(name)
            return _json(
                {
                    "stack_name": f"ffat-prod-{name}",
                    "stack_status": "UPDATE_COMPLETE",
                    "parameters": self.parameters.get(name, {}),
                    "outputs": [{"output_key": k, "output_value": v} for k, v in outputs.items()],
                }
            )
        if args[1:3] == ["template", "show"]:
            access = AccessState()
            spec = infra.build_stack_spec(Stack(name), self.deployment, access, upstream={})
            return _json(spec.template)
        if "--dry-run" in args:
            owned = not self.parameters["storage"][self.data.parameter]
            kinds = {"replaced": self.replaced, "updated": ["server_db"]}
            if name == "storage":
                kinds = {"deleted": [self.data.resource]} if owned else {}
            return _json(kinds)
        for parameter in (a for a in args if "=" in a):
            key, _, value = parameter.partition("=")
            self.parameters[name][key] = value
        return CommandResult()

    def _outputs(self, name: str) -> dict[str, str]:
        if name == "net":
            return _net_outputs()
        if name == "storage":
            return {
                self.data.output: self.parameters["storage"][self.data.parameter] or OLD.id,
                self.other.output: "engine",
            }
        return {}

    def _machine(self, command: Command, text: str) -> CommandResult:
        config = self.machines.config
        script = command.argv[-1]
        if command.argv == insertions.command(config).argv:
            return CommandResult(stdout=self.inserted)
        if "findmnt" in script:
            return CommandResult(
                returncode=0 if self.mounted and self.mounted[:20] in script else 1
            )
        if "sudo umount" in script:
            self.mounted = ""
        if "ffat-mount-volume" in script:
            self.mounted = NEW.id if NEW.id in script else OLD.id
        for role, files in self.machines.files.items():
            if command.argv == fetch_command(config, role).argv:
                return CommandResult(stdout=pack_files(files))
            if command.argv == history_command(config, role).argv:
                return CommandResult(stdout=self._history(role))
        for tag, version in self.schema.items():
            if command.argv == schema_command(config, tag).argv:
                pending = ["V2__b"] if version > 1 else []
                return _json({"version": 1, "pending": pending, "conflicts": []})
        return CommandResult()

    def _history(self, role: Role) -> str:
        return pack_files(
            {f"20251201T000000Z/{n}": c for n, c in self.previous.get(role, {}).items()}
        )

    previous: dict[Role, dict[str, bytes]] = field(default_factory=dict)

    # ------------------------------------------------------------------------- command

    def restore(self, *options: str, typed: str = NAME):
        context = AppContext(
            paths=DeployPaths(self.machines.dir),
            runner=self,
            openstack_binary="openstack",
            prompt=lambda _: typed,
            sleep=lambda _: None,
        )
        return CliRunner().invoke(app, ["db", "restore", NAME, *options], obj=context)

    def index(self, text: str) -> int:
        return next(i for i, c in enumerate(self.calls) if text in " ".join(c.argv))

    def ran(self, text: str) -> bool:
        return any(text in " ".join(c.argv) for c in self.calls)


def _net_outputs() -> dict[str, str]:
    return {name: f"{name}-value" for name in NET_OUTPUTS}


def _json(data: object) -> CommandResult:
    return CommandResult(stdout=json.dumps(data))


@pytest.fixture
def cloud(deploy_dir: Path) -> Cloud:
    return Cloud(Machines(deploy_dir))


# ----------------------------------------------------------------------------- db restore


def _assert_restored(cloud: Cloud) -> None:
    assert cloud.volumes[NEW.id]["name"] == OLD.name
    assert cloud.volumes[OLD.id]["name"].startswith("ffat-prod-vol-pgdata-replaced-")
    assert cloud.parameters["storage"][cloud.data.parameter] == NEW.id
    assert cloud.parameters["storage"][cloud.other.parameter] == ""  # the other one: untouched
    assert cloud.parameters["servers"][cloud.data.output] == NEW.id
    assert cloud.mounted == NEW.id
    assert not any("delete" in c.argv for c in cloud.calls)


def test_restore_swaps_the_volume_and_starts_the_version(cloud: Cloud) -> None:
    result = cloud.restore()
    assert result.exit_code == 0, result.output
    _assert_restored(cloud)
    order = [
        "volume create", "stack update --dry-run", "stop stream", "stop app", "stop postgres",
        "umount", "volume set", "stack update --wait", "ffat-mount-volume", "db status",
    ]  # fmt: skip
    indexes = [cloud.index(text) for text in order]
    assert indexes == sorted(indexes)
    assert "suits the restored database: v0.9.0" in result.output
    assert uploads(cloud) == {}  # the version in place suits: only started


def test_the_name_must_be_retyped(cloud: Cloud) -> None:
    assert cloud.restore(typed="yes").exit_code == 1
    assert not cloud.ran("compose stop") and not cloud.ran("volume create")


@pytest.mark.parametrize(
    ("counters", "inserted", "shown"),
    [
        ({"observations": "100"}, "observations|130\n", "observations: 30 rows"),
        ({}, "observations|130\n", "unknown"),
        ({"observations": "100"}, "", "unknown"),
    ],
)
def test_recent_data_is_not_lost_silently(
    cloud: Cloud, counters: dict[str, str], inserted: str, shown: str
) -> None:
    cloud.counters, cloud.inserted = counters, inserted
    refused = cloud.restore()
    assert refused.exit_code == 1 and shown in refused.output
    assert not cloud.ran("volume create") and not cloud.ran("compose stop")
    assert cloud.restore("--lose-recent-data").exit_code == 0
    _assert_restored(cloud)


def test_replacing_the_vm_is_refused_before_any_stop(cloud: Cloud) -> None:
    cloud.replaced, cloud.user_data_in_place = ["attach_db", "server_db"], False
    result = cloud.restore()
    assert result.exit_code == 1 and "server_db" in result.output
    assert not cloud.ran("compose stop") and cloud.volumes[OLD.id]["name"] == OLD.name


def test_a_vm_updated_in_place_is_accepted(cloud: Cloud) -> None:
    cloud.replaced = ["attach_db", "server_db"]  # Heat's preview, corrected by the plan
    result = cloud.restore()
    assert result.exit_code == 0, result.output


def test_another_pending_change_is_refused_before_any_stop(cloud: Cloud) -> None:
    cloud.parameters["servers"]["network_id"] = "older-value"
    cloud.replaced = ["attach_db", "server_db", "port_db"]
    result = cloud.restore()
    assert result.exit_code == 1 and "refused" in result.output
    assert not cloud.ran("compose stop") and cloud.volumes[OLD.id]["name"] == OLD.name


@pytest.mark.parametrize("failing", ["stop stream", "stop postgres", "sudo umount"])
def test_a_failure_before_the_swap_starts_everything_again(cloud: Cloud, failing: str) -> None:
    cloud.failing = failing
    result = cloud.restore()
    assert result.exit_code == 1 and "boom" in result.output
    assert cloud.volumes[OLD.id]["name"] == OLD.name and cloud.mounted == OLD.id
    started = [c.argv[7] for c in cloud.calls if c.argv[-1].endswith("docker compose up -d")]
    assert started == ["ffat-db", "ffat-compute", "ffat-explorer"]


@pytest.mark.parametrize(
    "failing",
    [f"--name {OLD.name} {NEW.id}", "stack update --wait", "ffat-mount-volume", "stack template"],
)
def test_an_interrupted_restore_continues(cloud: Cloud, failing: str) -> None:
    cloud.failing = failing
    first = cloud.restore()
    assert first.exit_code == 1
    cloud.failing, cloud.inserted = "", "" if not cloud.mounted else cloud.inserted
    options = ["--lose-recent-data"] if cloud.volumes[OLD.id]["name"] == OLD.name else []
    again = cloud.restore(*options)
    assert again.exit_code == 0, again.output
    _assert_restored(cloud)
    assert sum("volume create" in " ".join(c.argv) for c in cloud.calls) == 1


def test_the_version_before_the_migration_is_started(cloud: Cloud) -> None:
    for role, files in cloud.machines.files.items():
        record = json.loads(files["deployed.json"]) | {"tag": "v0.8.0"}
        cloud.previous[role] = {**files, "deployed.json": json.dumps(record).encode()}
    cloud.schema = {"v0.9.0": 2, "v0.8.0": 1}  # v0.9.0 would migrate again
    result = cloud.restore()
    assert result.exit_code == 0, result.output
    assert "suits the restored database: v0.8.0" in result.output
    sent = uploads(cloud)
    assert {json.loads(f["attempt.json"])["tag"] for f in sent.values()} == {"v0.8.0"}
    assert set(sent) == {"ffat-compute", "ffat-explorer"}


def test_no_known_version_leaves_the_stream_stopped(cloud: Cloud) -> None:
    cloud.schema = {}
    result = cloud.restore()
    assert result.exit_code == 1 and "no version of the compute's history" in " ".join(
        result.output.split()
    )
    assert cloud.mounted == NEW.id and uploads(cloud) == {}


def test_a_second_restore_replaces_the_adopted_volume(cloud: Cloud) -> None:
    """Nothing but an output changes in storage: the stack has to be updated all the same."""
    assert cloud.restore().exit_code == 0
    cloud.parameters["storage"][cloud.data.parameter] = "older-adopted"
    spec = infra.build_stack_spec(
        Stack.STORAGE, cloud.deployment, AccessState(), [Adoption(cloud.data, NEW.id)]
    )
    lines: list[str] = []
    session = infra.InfraSession(
        deployment=cloud.deployment,
        paths=DeployPaths(cloud.machines.dir),
        cli=OpenStackCli("test-cloud", "openstack"),
        runner=cloud,
        echo=lines.append,
        confirm=lambda _: True,
    )
    planned = infra.plan(session, spec)
    assert planned.outputs == (cloud.data.output,) and not planned.up_to_date
    infra.apply(session, spec, allow_replace={cloud.data.resource}, assume_yes=True)
    assert cloud.parameters["storage"][cloud.data.parameter] == NEW.id
    assert f"  ~ outputs: {cloud.data.output}" in lines and "  no change" not in lines


def test_the_other_volume_stays_adopted(cloud: Cloud) -> None:
    cloud.parameters["storage"][cloud.other.parameter] = "engine"
    assert cloud.restore().exit_code == 0
    assert cloud.parameters["storage"][cloud.other.parameter] == "engine"


def test_a_deployment_that_failed_is_not_the_version_started(cloud: Cloud) -> None:
    good = dict(cloud.machines.files[Role.COMPUTE])
    cloud.previous[Role.COMPUTE] = good
    cloud.machines.fail(Role.COMPUTE, "v2.0.0")
    assert cloud.restore().exit_code == 0
    sent = uploads(cloud)["ffat-compute"]  # its files are sent again, with their image
    assert json.loads(sent["attempt.json"])["tag"] == "v0.9.0"


def test_health_is_checked_after_the_restore(cloud: Cloud) -> None:
    (check,) = health_checks(Role.COMPUTE)
    cloud.failing = check.command[0]
    result = cloud.restore()
    assert result.exit_code == 1 and "stream running" in result.output
    _assert_restored(cloud)
