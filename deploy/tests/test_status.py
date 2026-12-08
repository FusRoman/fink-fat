"""Tests of finkfat_ops.status (parsers, report, collection)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from finkfat_ops.checks import Level
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.deploy import DeployRecord
from finkfat_ops.naming import Role
from finkfat_ops.runner import CommandError, CommandResult, FakeRunner
from finkfat_ops.schema import SchemaState
from finkfat_ops.status import (
    SECTION_MARK,
    Expected,
    RoleStatus,
    ServiceState,
    SyncState,
    TrackingState,
    build_report,
    collect_role,
    describe_stream,
    parse_certificate_expiry,
    parse_date,
    parse_disk_percent,
    parse_sections,
    parse_services,
    parse_sync,
    parse_tracking,
    role_status,
    status_command,
    status_script,
    vm_states,
)
from finkfat_ops.vm import ServerInfo

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
CONFIG = Path("/d/.state/ssh_config")
PS_LINES = (
    '{"Service":"stream","State":"running","Health":"","Status":"Up 3 days"}\n'
    '{"Service":"app","State":"restarting","Health":"","Status":"Restarting (1) 5 s ago"}\n'
)
DF = (
    "Filesystem     1024-blocks     Used Available Capacity Mounted on\n"
    "/dev/vdb        205314024 84000000 110000000      43% /srv/finkfat\n"
)
RECORD = '{"role": "compute", "tag": "v1.0.0", "config": "abc", "deployed_at": "2026-11-26"}'


SCHEMA = '{"version": 1, "applied": ["V1__a"], "pending": [], "conflicts": []}'


def _output(**sections: str) -> str:
    return "".join(f"{SECTION_MARK}{name}\n{text}\n" for name, text in sections.items())


def test_sections_and_parsers() -> None:
    sections = parse_sections(_output(record=RECORD, ps=PS_LINES, df=DF))
    assert set(sections) == {"record", "ps", "df"}
    services = parse_services(sections["ps"])
    assert [s.name for s in services] == ["app", "stream"]
    assert not services[0].ok and services[1].ok
    assert parse_disk_percent(DF) == 43
    assert parse_disk_percent("") is None


def test_services_as_json_array() -> None:
    array = json.dumps([{"Service": "postgres", "State": "running", "Health": "unhealthy"}])
    (postgres,) = parse_services(array)
    assert postgres.health == "unhealthy" and not postgres.ok
    assert parse_services("not json") == []


def test_sync_and_certificate() -> None:
    sync = parse_sync("61001|2026-11-27 03:00:00.5+00\n")
    assert sync == SyncState(61001, datetime(2026, 11, 27, 3, 0, 0, 500000, tzinfo=UTC))
    assert parse_sync("") is None
    verbose = "*  start date: Nov  1 00:00:00 2026 GMT\n*  expire date: Jan 30 23:59:59 2027 GMT\n"
    assert parse_certificate_expiry(verbose) == datetime(2027, 1, 30, 23, 59, 59, tzinfo=UTC)
    assert parse_certificate_expiry("no tls") is None


def test_sync_record_without_a_synced_night() -> None:
    # `convert` records a NULL night, and so does `fink-fat db resync` or
    # `db adopt-run` when no sync ever ran: `psql -At` prints NULL as an
    # empty field. Neither is a nightly sync.
    assert parse_sync("|2026-11-27 03:00:00.5+00\n") is None
    assert parse_sync("|\n") is None
    assert parse_sync("61001|\n") is None


def test_script_reads_the_sync_state_on_the_db_only(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    assert "fink_fat_sync_state" in status_script(Role.DB, infra)
    assert "df -P /srv/pgdata" in status_script(Role.DB, infra)
    assert "fink_fat_sync_state" not in status_script(Role.COMPUTE, infra)
    assert "df -P /;" in status_script(Role.EXPLORER, infra)


def test_vm_states(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    states = vm_states(infra, [ServerInfo("1", "ffat-prod-db", "SHUTOFF")])
    assert states[Role.DB] == "SHUTOFF"
    assert states[Role.COMPUTE] == "absent"


def _healthy(role: Role, tag: str = "v1.0.0", config: str = "abc") -> RoleStatus:
    return RoleStatus(
        role=role,
        vm_status="ACTIVE",
        services=[ServiceState("svc", "running", status="Up")],
        record=DeployRecord(tag, config, "2026-11-26"),
        disk_percent=40,
    )


def _expected(**fingerprints: str) -> Expected:
    prints = {Role(k): v for k, v in fingerprints.items()}
    return Expected("v1.0.0", prints, "fink-fat.example.org")


def test_healthy_instance_has_no_finding() -> None:
    statuses = [_healthy(role) for role in (Role.DB, Role.COMPUTE, Role.EXPLORER)]
    report = build_report(
        statuses,
        _expected(db="abc", compute="abc", explorer="abc"),
        sync=SyncState(61001, NOW - timedelta(hours=9)),
        certificate_expiry=NOW + timedelta(days=60),
        now=NOW,
    )
    assert report.findings == [] and report.healthy and report.drifted == []


def test_problems_are_reported() -> None:
    statuses = [
        RoleStatus(Role.DB, "SHUTOFF"),
        _healthy(Role.COMPUTE, tag="v0.9.0", config="old"),
        RoleStatus(Role.EXPLORER, "ACTIVE", error="Connection timed out"),
    ]
    report = build_report(
        statuses,
        _expected(compute="new"),
        sync=None,
        certificate_expiry=NOW + timedelta(days=5),
        now=NOW,
    )
    messages = {f.message: f.level for f in report.findings}
    assert messages["db: VM SHUTOFF"] == Level.ERROR
    assert messages["explorer: Connection timed out"] == Level.ERROR
    assert messages["compute: runs v0.9.0, infra.yaml says v1.0.0"] == Level.WARN
    assert messages["compute: configuration differs from deploy/ (drift)"] == Level.WARN
    assert messages["certificate expires in 5 days"] == Level.WARN
    assert report.drifted == [Role.COMPUTE]
    assert not report.healthy


def test_container_down_disk_full_and_old_sync() -> None:
    db = RoleStatus(
        Role.DB,
        "ACTIVE",
        services=[ServiceState("postgres", "exited", status="Exited (1)")],
        record=DeployRecord("v1.0.0", "abc", "x"),
        disk_percent=91,
    )
    report = build_report(
        [db],
        Expected("v1.0.0", {}, None),
        sync=SyncState(61000, NOW - timedelta(days=3)),
        certificate_expiry=None,
        now=NOW,
    )
    messages = [f.message for f in report.findings]
    assert "db: postgres is exited (Exited (1))" in messages
    assert "db: disk 91% full" in messages
    assert "last nightly sync is 3 d old" in messages


OPENED = "2026-11-28T02:48:03Z  INFO stream: night opened night_id=61371\n"
CLOSED = "2026-11-28T09:04:36Z  INFO stream: night closed night_id=61371 trigger=MorningTwilight\n"
CAUGHT_UP = "2026-11-28T02:50:17Z  INFO consumer: caught up with the Kafka stream stats=…\n"
BEHIND = "2026-11-28T02:50:06Z  INFO consumer: behind the Kafka stream, consuming a backlog\n"


def test_tracking_is_read_from_the_last_lines() -> None:
    def read(text: str) -> tuple[bool, bool] | None:
        state = parse_tracking(text)
        return (state.caught_up, state.open_night) if state else None

    assert parse_tracking("") is None
    assert parse_tracking(OPENED) is None  # the Kafka position is unknown
    assert read(BEHIND + OPENED + CAUGHT_UP + CLOSED) == (True, False)
    assert read(BEHIND + OPENED + CAUGHT_UP) == (True, True)
    assert read(CAUGHT_UP + CLOSED + BEHIND) == (False, False)


def _sync_messages(tracking: TrackingState | None, days: int, state: str = "running") -> list[str]:
    compute = RoleStatus(
        Role.COMPUTE,
        "ACTIVE",
        services=[ServiceState("stream", state)],
        record=DeployRecord("v1.0.0", "abc", "x"),
        tracking=tracking,
    )
    report = build_report(
        [_healthy(Role.DB), compute],
        Expected("v1.0.0", {}, None),
        sync=SyncState(61371, NOW - timedelta(days=days)),
        certificate_expiry=None,
        now=NOW,
    )
    return [f.message for f in report.findings if "sync" in f.message]


def test_an_old_sync_is_fine_while_there_is_no_alert() -> None:
    idle = TrackingState(caught_up=True, open_night=False)
    assert _sync_messages(idle, 3) == []
    (silent,) = _sync_messages(idle, 8)
    assert "no alert since the sync 8 d ago" in silent
    for busy in (None, TrackingState(False, False), TrackingState(True, True)):
        assert _sync_messages(busy, 3) == ["last nightly sync is 3 d old"]
    # A stopped stream reports nothing: its last line says nothing about now.
    assert _sync_messages(idle, 3, state="exited") == ["last nightly sync is 3 d old"]


def test_a_deployment_that_failed_midway_is_reported() -> None:
    for tag, config, reported in (
        ("v1.0.0", "abc", False),
        ("v9.9.9", "abc", True),
        ("v1.0.0", "new", True),
    ):
        status = replace(_healthy(Role.EXPLORER), attempt=DeployRecord(tag, config, ""))
        report = build_report(
            [status],
            _expected(explorer="abc"),
            sync=None,
            certificate_expiry=NOW + timedelta(days=60),
            now=NOW,
        )
        fixes = [f.fix for f in report.findings if f"last deployment ({tag}) failed" in f.message]
        assert fixes == (["ff-ops update explorer"] if reported else [])


def test_schema_is_read_on_the_compute_and_reported(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    assert "db status --json" in status_script(Role.COMPUTE, infra)
    assert "db status --json" not in status_script(Role.DB, infra)
    for schema, level in (
        (SchemaState(1), None),
        (SchemaState(1, ("V2__b",)), Level.WARN),
        (SchemaState(2, (), ("V2__b",)), Level.ERROR),
        (None, None),
    ):
        report = build_report(
            [replace(_healthy(Role.COMPUTE), schema=schema)],
            _expected(compute="abc"),
            sync=None,
            certificate_expiry=NOW + timedelta(days=60),
            now=NOW,
        )
        assert report.schema == schema
        assert [f.level for f in report.findings] == ([level] if level else [])


def _kafka_report(**changes: object):
    return build_report(
        [replace(_healthy(Role.COMPUTE), **changes)],
        _expected(compute="abc"),
        sync=None,
        certificate_expiry=NOW + timedelta(days=60),
        now=NOW,
    )


def test_a_kafka_broker_that_does_not_answer_is_reported() -> None:
    (finding,) = _kafka_report(kafka_failure=NOW - timedelta(minutes=1)).findings
    assert finding.level == Level.WARN and "Kafka broker" in finding.message
    assert _kafka_report(kafka_failure=NOW - timedelta(minutes=10)).findings == []  # over


def test_a_backlog_is_only_reported_when_it_lasts() -> None:
    short, long = (
        TrackingState(caught_up=False, open_night=True, since=NOW - timedelta(minutes=m))
        for m in (5, 45)
    )
    assert _kafka_report(tracking=short).findings == []
    report = _kafka_report(tracking=long)
    (finding,) = report.findings
    assert "behind Kafka for 45 min" in finding.message
    assert describe_stream(report, NOW) == " — behind Kafka for 45 min"
    ok = TrackingState(caught_up=True, open_night=False, since=NOW)
    assert describe_stream(_kafka_report(tracking=ok), NOW) == " — caught up, no alert since"


def test_the_dates_come_from_the_logs_without_the_broker_address(deploy_dir: Path) -> None:
    state = parse_tracking("2026-11-27T11:00:00.5Z  INFO x: behind the Kafka stream, backlog\n")
    assert state and state.since == datetime(2026, 11, 27, 11, 0, 0, 500000, tzinfo=UTC)
    assert parse_date("") is None and parse_date("2026-11-27T11:00:00") is None
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    assert "tail -n 1 | cut -d' ' -f1" in status_script(Role.COMPUTE, infra)


def test_never_deployed_and_missing_certificate() -> None:
    report = build_report(
        [RoleStatus(Role.EXPLORER, "ACTIVE")],
        _expected(),
        sync=None,
        certificate_expiry=None,
        now=NOW,
    )
    messages = {f.message: f.level for f in report.findings}
    assert messages["explorer: never deployed"] == Level.WARN
    assert messages["https://fink-fat.example.org/: no valid certificate"] == Level.ERROR


def test_collect_role(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    command = status_command(CONFIG, Role.COMPUTE, infra)
    output = _output(record=RECORD, attempt=RECORD, ps=PS_LINES, df=DF, schema=SCHEMA)
    runner = FakeRunner().on(command.argv, CommandResult(stdout=output))
    status, raw = collect_role(runner, CONFIG, Role.COMPUTE, infra, "ACTIVE")
    assert status.record and status.record.tag == "v1.0.0"
    assert status.schema == SchemaState(1)
    assert status.attempt == status.record and not status.unfinished
    assert status.disk_percent == 43 and raw == output

    failing = FakeRunner().on(command.argv, CommandResult(returncode=255, stderr="timed out\n"))
    status, _ = collect_role(failing, CONFIG, Role.COMPUTE, infra, "ACTIVE")
    assert status.error == "timed out"

    class Raising:
        def run(self, command, *, check=True):
            raise CommandError(command, "program not found: ssh")

    status, _ = collect_role(Raising(), CONFIG, Role.COMPUTE, infra, "ACTIVE")
    assert status.error and "program not found" in status.error

    status, _ = collect_role(FakeRunner(), CONFIG, Role.COMPUTE, infra, "SHUTOFF")
    assert status.vm_status == "SHUTOFF"  # no SSH attempted


def test_docker_ignoring_the_data_volume_is_reported(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    assert "RequiresMountsFor" in status_script(Role.DB, infra)
    assert "RequiresMountsFor" not in status_script(Role.EXPLORER, infra)
    for answer, reported in (("waits", 0), ("ignores", 1), ("", 0)):
        status = role_status(Role.DB, "ACTIVE", _output(record=RECORD, volume=answer), None)
        assert status.ignores_volume == bool(reported)
        report = build_report([status], _expected(), sync=None, certificate_expiry=None, now=NOW)
        assert sum("data volume" in f.message for f in report.findings) == reported
