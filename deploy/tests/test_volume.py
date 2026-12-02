"""Tests of finkfat_ops.volume (commands, parsing, management labels)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from finkfat_ops.heat.storage import DataVolume
from finkfat_ops.naming import Role
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.runner import CommandResult, FakeRunner
from finkfat_ops.volume import (
    ORPHAN,
    Quota,
    SnapshotError,
    SnapshotInfo,
    VolumeDetail,
    VolumeInfo,
    create_snapshot,
    device_path,
    extend_command,
    list_by_name_command,
    management,
    parse_quotas,
    parse_snapshot_list,
    parse_volume_list,
    parse_volume_show,
    premigrate_target,
    prunable,
    short_quotas,
    snapshot_command,
    snapshot_delete_command,
    snapshot_list_command,
    snapshot_name,
)

CLI = OpenStackCli(cloud="test-cloud", binary="openstack")
PGDATA = DataVolume(Role.DB, "vol_pgdata", "ffat-prod-vol-pgdata", 500)


def test_list_by_name_command() -> None:
    assert list_by_name_command(CLI, "ffat-prod-vol-pgdata").argv == (
        *("openstack", "--os-cloud", "test-cloud"),
        *("volume", "list", "--name", "ffat-prod-vol-pgdata", "-f", "json"),
    )


def test_volume_list_parsing() -> None:
    data = [
        {"ID": "v1", "Name": "ffat-prod-vol-pgdata", "Status": "in-use", "Size": 500,
         "Attached to": "Attached to s1 on /dev/vdb "},
        {"ID": "v2", "Name": "ffat-prod-vol-engine", "Status": "available", "Size": 200,
         "Attached to": ""},
    ]  # fmt: skip
    assert parse_volume_list(data) == [
        VolumeInfo("v1", "ffat-prod-vol-pgdata", "in-use", 500, "Attached to s1 on /dev/vdb"),
        VolumeInfo("v2", "ffat-prod-vol-engine", "available", 200, ""),
    ]
    assert parse_volume_list(None) == []
    attachments = [{"server_id": "s1", "device": "/dev/vdb", "volume_id": "v1"}]
    (attached,) = parse_volume_list([{**data[0], "Attached to": attachments}])
    assert attached.attached_to == "s1 on /dev/vdb"
    assert parse_volume_list([{**data[0], "Attached to": []}])[0].attached_to == ""


def test_snapshot_name_and_command() -> None:
    name = snapshot_name(PGDATA, datetime(2026, 11, 24, 9, 30, 0, tzinfo=UTC))
    assert name == "ffat-prod-vol-pgdata-20261124T093000Z"
    argv = snapshot_command(CLI, "v1", name).argv
    # Explicit: otherwise the client may ask for a version that refuses a volume in use.
    assert argv[3:8] == ("--os-volume-api-version", "3.66", "volume", "snapshot", "create")
    assert argv[argv.index("--volume") + 1] == "v1"
    assert "--force" not in argv
    assert argv[-3:] == (name, "-f", "json")


def test_management_labels() -> None:
    assert management(PGDATA, "v1", {"vol_pgdata_existing_id": "v1"}, None) == "adopted"
    assert management(PGDATA, "v1", {}, {"vol_pgdata_id": "v1"}) == "created"
    assert management(PGDATA, "v1", None, None) == ORPHAN


def _snapshot(
    day: int, name: str | None = None, status: str = "available", volume: str = "v1"
) -> SnapshotInfo:
    name = name or f"ffat-prod-premigrate-v1.{day}.0-202611{day:02}T093000Z"
    date = f"2026-11-{day:02}T09:30:00.000000"
    return SnapshotInfo(f"s{day}", name, status, 500, date, volume, Role.DB)


def test_snapshot_list_keeps_only_the_volume_asked_for() -> None:
    argv = snapshot_list_command(CLI, "v1").argv
    assert argv[3:] == ("volume", "snapshot", "list", "--long", "--volume", "v1", "-f", "json")
    item = {
        "ID": "s1",
        "Name": "n",
        "Status": "available",
        "Size": 500,
        "Created At": "2026-11-24T09:30:00.000000",
        "Volume": "v1",
    }
    # What a server ignoring the filter would return: another team's, and one without volume.
    others = [{**item, "ID": "s2", "Volume": "v2"}, {"ID": "s3", "Name": "n"}]
    (found,) = parse_snapshot_list([item, *others], "v1", Role.DB)
    assert (found.id, found.size_gb, found.volume_id) == ("s1", 500, "v1")
    assert parse_snapshot_list(None, "v1", Role.DB) == []


def test_premigrate_target_is_read_in_the_name() -> None:
    assert premigrate_target("prod", _snapshot(1)) == "v1.1.0"
    pre = _snapshot(1, "ffat-prod-premigrate-v1.2.0-rc1-20261124T093000Z")
    assert premigrate_target("prod", pre) == "v1.2.0-rc1"
    for name in (
        "ffat-prod-vol-pgdata-20261124T093000Z",
        "ffat-test-premigrate-v1.2.0-20261124T093000Z",
        "ffat-prod-premigrate-v1.2.0",
    ):
        assert premigrate_target("prod", _snapshot(1, name)) is None


def test_only_old_premigrate_snapshots_are_prunable() -> None:
    by_hand = _snapshot(1, "ffat-prod-vol-pgdata-20261101T093000Z")
    broken = _snapshot(9, status="error")  # not counted among the 3 kept
    snapshots = [by_hand, broken, *(_snapshot(day) for day in (2, 6, 3, 5, 4))]
    assert [s.id for s in prunable("prod", snapshots)] == ["s3", "s2"]
    assert prunable("prod", [_snapshot(d) for d in (1, 2, 3)]) == []
    # Those of a volume replaced by a restore count too.
    other = [_snapshot(d, volume="v2") for d in (1, 2)]
    assert [s.id for s in prunable("prod", [*other, _snapshot(3), _snapshot(4)])] == ["s1"]


def test_snapshots_are_deleted_by_id() -> None:
    argv = snapshot_delete_command(CLI, "s1").argv
    assert argv[3:] == ("volume", "snapshot", "delete", "s1")


def test_quotas_are_read_and_compared() -> None:
    rows = [
        {"Resource": "snapshots", "Limit": 20, "In Use": 18, "Reserved": 1},
        {"Resource": "gigabytes", "Limit": -1, "In Use": 5, "Reserved": 0},
        {"Resource": "odd", "Limit": None, "In Use": "N/A", "Reserved": 0},
    ]
    snapshots, gigabytes = parse_quotas(rows)
    assert snapshots == Quota("snapshots", 20, 19)
    assert snapshots.has_room(1) and not snapshots.has_room(2)
    assert gigabytes.has_room(10**9)
    assert parse_quotas(None) == []


# ---------------------------------------------------------------------------- extension


def test_device_path_is_the_virtio_serial() -> None:
    assert device_path("0123456789abcdefghij-rest") == "/dev/disk/by-id/virtio-0123456789abcdefghij"


def test_an_attached_volume_is_extended_with_the_api_that_allows_it() -> None:
    assert extend_command(CLI, "v1", 800).argv == (
        *("openstack", "--os-cloud", "test-cloud", "--os-volume-api-version", "3.42"),
        *("volume", "set", "--size", "800", "v1"),
    )


def test_volume_show_gives_the_size() -> None:
    data = {"id": "v1", "name": "n", "status": "in-use", "size": 800}
    assert parse_volume_show(data) == VolumeDetail("v1", "n", "in-use", "", 800)
    assert parse_volume_show({"id": "v1"}) == VolumeDetail("v1", "", "", "", 0)


def test_short_quotas_lists_only_what_does_not_fit() -> None:
    quotas = [Quota("gigabytes", 1000, 900), Quota("snapshots", -1, 50), Quota("volumes", 1, 1)]
    needed = {"gigabytes": 200, "snapshots": 1}
    assert short_quotas(quotas, needed) == [(quotas[0], 200)]


def test_a_snapshot_is_waited_for() -> None:
    show = [*CLI.command("volume", "snapshot", "show").argv[:5]]
    runner = (
        FakeRunner()
        .on(["openstack"], CommandResult(stdout='{"id": "s1", "status": "creating"}'), times=1)
        .on(show, CommandResult(stdout='{"status": "creating"}'), times=1)
        .on(show, CommandResult(stdout='{"status": "available"}'))
    )
    command = snapshot_command(CLI, "v1", "name")
    assert create_snapshot(runner, command, "name", CLI, lambda _: None) == "s1"
    assert len(runner.calls) == 3


def test_a_snapshot_in_error_is_reported() -> None:
    runner = FakeRunner().on(["openstack"], CommandResult(stdout='{"id": "s1", "status": "error"}'))
    command = snapshot_command(CLI, "v1", "name")
    with pytest.raises(SnapshotError, match="is error"):
        create_snapshot(runner, command, "name", CLI, lambda _: None)
