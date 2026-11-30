"""Tests of finkfat_ops.release and of ``ff-ops update`` / ``ff-ops rollback``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from machines import Machines, uploads

from finkfat_ops.checks import Level
from finkfat_ops.config import DeployPaths
from finkfat_ops.deploy import DeployRecord, config_fingerprint, health_checks, pack_files
from finkfat_ops.fink_config import ENGINE_FILE, Deployed, history_command, local_config
from finkfat_ops.naming import Role
from finkfat_ops.release import (
    RolePlan,
    last_change,
    plan_role,
    prefetch_finding,
    previous_deployment,
    rollback_target,
    schema_command,
    schema_findings,
)
from finkfat_ops.runner import CommandResult, FakeRunner

UP_TO_DATE = json.dumps({"version": 1, "applied": ["V1__a"], "pending": [], "conflicts": []})


def _deployed(
    tag: str, engine: bytes, operation: str = "", name: str = "", *, failed_tag: str | None = None
) -> Deployed:
    files = {"compose.yml": b"c", ENGINE_FILE: engine}
    fingerprint = config_fingerprint(files)
    record = DeployRecord(tag, fingerprint, f"at-{operation}", operation)
    sent = DeployRecord(failed_tag, fingerprint, "", "9") if failed_tag else None
    return Deployed(files, record, name, sent)


# -------------------------------------------------------------------------------- plan


def test_plan_tells_what_changes() -> None:
    before = _deployed("v1", b"e")
    assert not plan_role(Role.COMPUTE, before, "v1", before.files).needed
    plan = plan_role(Role.COMPUTE, before, "v2", {**before.files, ENGINE_FILE: b"f"})
    assert plan.needed and plan.changes_tag and plan.changed_files == [ENGINE_FILE]
    assert plan.describe() == f"compute: images v1 → v2; files: {ENGINE_FILE}"


def test_the_db_does_not_follow_the_tag() -> None:
    before = _deployed("v1", b"e")
    assert not plan_role(Role.DB, before, "v2", before.files).needed


def test_a_deployment_that_failed_is_completed_even_with_the_same_files() -> None:
    before = _deployed("v1", b"e", failed_tag="v2")
    assert not before.complete and before.tag == "v2"
    plan = plan_role(Role.COMPUTE, before, "v2", before.files)
    assert plan.needed and "to complete" in plan.describe()
    assert not plan.changes_tag and plan.checks_image  # v2 may not even exist
    assert plan_role(Role.COMPUTE, before, "v1", before.files).changes_tag
    assert not plan_role(Role.DB, before, "v2", before.files).checks_image


# ------------------------------------------------------------------------------ checks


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


def test_prefetch_failure_names_the_tag() -> None:
    finding = prefetch_finding(Role.COMPUTE, "v9", CommandResult(returncode=1, stderr="x\ndenied"))
    assert finding.level == Level.ERROR and "v9" in finding.message and "denied" in finding.message


# ---------------------------------------------------------------------------- rollback


def test_rollback_skips_identical_redeployments() -> None:
    current = _deployed("v2", b"e", operation="4")
    history = [
        _deployed("v2", b"e", operation="3", name="c"),
        _deployed("v1", b"e", operation="2", name="b"),
        _deployed("v1", b"d", operation="1", name="a"),
    ]
    target = rollback_target(Role.COMPUTE, current, history)
    assert target is not None
    assert (target.name, target.plan.tag, target.since) == ("b", "v1", "3")
    named = rollback_target(Role.COMPUTE, current, history, "a")
    assert named is not None and named.plan.changed_files == [ENGINE_FILE]
    with pytest.raises(ValueError, match="available: c, b, a"):
        rollback_target(Role.COMPUTE, current, history, "z")
    assert rollback_target(Role.COMPUTE, current, history[:1]) is None


def test_rollback_of_a_failed_tag_change_goes_to_the_recorded_one() -> None:
    current = _deployed("v1", b"e", operation="1", failed_tag="v2")
    target = rollback_target(Role.COMPUTE, current, [_deployed("v1", b"e", "1", "a")])
    assert target is not None and target.plan.tag == "v1" and target.since == "9"


def test_only_the_machines_of_the_last_command_go_back() -> None:
    compute = rollback_target(
        Role.COMPUTE, _deployed("v1", b"new", "3"), [_deployed("v1", b"old", "1", "a")]
    )
    explorer = rollback_target(
        Role.EXPLORER, _deployed("v1", b"x", "2"), [_deployed("v0", b"x", "1", "a")]
    )
    assert compute and explorer
    assert last_change([compute, explorer]) == [compute]
    assert last_change([]) == []


def test_previous_deployment_is_the_last_good_one() -> None:
    good = _deployed("v1", b"e")
    assert previous_deployment(good, []) is good
    entry = _deployed("v0", b"e", name="a")
    assert previous_deployment(_deployed("v1", b"e", failed_tag="v2"), [entry]) is entry
    assert previous_deployment(Deployed({}), []) is None


# ------------------------------------------------------------------------ the commands


def _runner(machines: Machines, *failing: Role, schema: str = UP_TO_DATE) -> FakeRunner:
    """Machines answering every command; the health check of ``failing`` fails once."""
    runner = machines.runner()
    first = FakeRunner()
    for role in failing:
        (check,) = health_checks(role)
        first.on(machines.ssh(role, *check.command), CommandResult(returncode=1), times=1)
    for role in Role:
        first.on(history_command(machines.config, role).argv, CommandResult())
    for tag in ("v0.9.0", "v1.0.0", "v2.0.0"):
        first.on(schema_command(machines.config, tag).argv, CommandResult(stdout=schema))
    runner.responses[:0] = first.responses
    return runner


def _tags(runner: FakeRunner) -> list[tuple[str, str]]:
    """Machine and image tag of every bundle sent, in order."""
    return [
        (call.argv[7], json.loads(uploads_of(call)["attempt.json"])["tag"])
        for call in runner.calls
        if "tar -xzpf" in call.argv[-1]
    ]


def uploads_of(call) -> dict[str, bytes]:
    """Files of one bundle."""
    (files,) = uploads(FakeRunner(calls=[call])).values()
    return files


def test_update_to_a_tag_sends_compute_then_explorer(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v2.0.0")
    assert result.exit_code == 0, result.output
    assert "compute: images v0.9.0 → v2.0.0" in result.output
    assert _tags(runner) == [("ffat-compute", "v2.0.0"), ("ffat-explorer", "v2.0.0")]
    scripts = [call.argv[-1] for call in runner.calls]
    pulls = [i for i, s in enumerate(scripts) if "docker pull" in s]
    sent = [i for i, s in enumerate(scripts) if "tar -xzpf" in s]
    assert len(pulls) == 2 and max(pulls) < min(sent)  # images first
    assert any("fink-fat-engine:v2.0.0 config check" in s for s in scripts)
    assert "set images.tag to v2.0.0" in result.output


def test_update_with_nothing_to_do(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v0.9.0")
    assert result.exit_code == 0, result.output
    assert "everything already runs v0.9.0" in result.output
    assert len(runner.calls) == 2


def test_update_only_deploys_what_changed(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change('"3 min"', '"4 min"', "config/stream.yaml")
    runner = _runner(machines)
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v0.9.0")
    assert result.exit_code == 0, result.output
    assert _tags(runner) == [("ffat-compute", "v0.9.0")]
    assert not any("db status" in call.argv[-1] for call in runner.calls)  # same image


@pytest.mark.parametrize(
    ("status", "message"),
    [
        ({"version": 1, "pending": ["V2__b"], "conflicts": []}, "migrates the database"),
        ({"version": 2, "pending": [], "conflicts": ["V2__b"]}, "cannot run on this database"),
    ],
)
def test_update_refuses_a_schema_change(deploy_dir: Path, status: dict, message: str) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines, schema=json.dumps(status))
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v2.0.0")
    assert result.exit_code == 1 and message in result.output
    assert _tags(runner) == []


def test_update_to_an_unpublished_tag_touches_nothing(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    image = "ghcr.io/fusroman/fink-fat-engine:v2.0.0"
    missing = FakeRunner().on(
        machines.ssh(Role.COMPUTE, f"docker pull --quiet {image}"),
        CommandResult(returncode=1, stderr="manifest unknown"),
    )
    runner.responses[:0] = missing.responses
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v2.0.0")
    assert result.exit_code == 1 and "manifest unknown" in result.output
    assert _tags(runner) == []
    assert not any("config check" in call.argv[-1] for call in runner.calls)


def test_an_unpublished_tag_already_attempted_is_refused_again(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.fail(Role.EXPLORER, "v2.0.0")
    runner = _runner(machines)
    missing = FakeRunner().on(
        machines.ssh(
            Role.EXPLORER, "docker pull --quiet ghcr.io/fusroman/fink-fat-explorer:v2.0.0"
        ),
        CommandResult(returncode=1, stderr="manifest unknown"),
    )
    runner.responses[:0] = missing.responses
    result = machines.ff_ops(runner, "update", "explorer", "--tag", "v2.0.0")
    assert result.exit_code == 1 and "manifest unknown" in result.output
    assert _tags(runner) == []


def test_a_failed_update_goes_back_and_stops(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    runner = _runner(machines, Role.COMPUTE)
    result = machines.ff_ops(runner, "update", "compute", "explorer", "--tag", "v2.0.0")
    assert result.exit_code == 1
    assert "compute failed and went back to v0.9.0" in " ".join(result.output.split())
    assert _tags(runner) == [("ffat-compute", "v2.0.0"), ("ffat-compute", "v0.9.0")]
    restored = uploads(runner)["ffat-compute"]  # the last one sent
    assert b"branch_cap: 10" in restored[ENGINE_FILE]
    assert any("logs --no-color" in call.argv[-1] for call in runner.calls)


def test_a_failed_explorer_gets_its_caddyfile_back(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    old = machines.files[Role.EXPLORER]["Caddyfile"]
    local = yaml.safe_load((deploy_dir / "infra.local.yaml").read_text(encoding="utf-8"))
    local["explorer_domain"] = "new.example.org"
    (deploy_dir / "infra.local.yaml").write_text(yaml.safe_dump(local), encoding="utf-8")
    runner = _runner(machines, Role.EXPLORER)
    result = machines.ff_ops(runner, "update", "explorer", "--tag", "v0.9.0")
    assert result.exit_code == 1 and "+new.example.org {" in result.output
    assert uploads(runner)["ffat-explorer"]["Caddyfile"] == old


def test_refused_by_the_operator_or_in_dry_run(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    args = ("update", "compute", "--tag", "v2.0.0")
    assert machines.ff_ops(runner, *args, accept=False).exit_code == 1
    assert _tags(runner) == []


def _with_history(machines: Machines, runner: FakeRunner, role: Role, tag: str) -> None:
    files = {n: c for n, c in machines.files[role].items() if n != "deployed.json"}
    record = {"tag": tag, "config": "x", "deployed_at": "2025-12-01T00:00:00+00:00"}
    entry = {**files, "deployed.json": json.dumps(record).encode()}
    archive = pack_files({f"20251201T000000Z/{n}": c for n, c in entry.items()})
    answer = FakeRunner().on(
        history_command(machines.config, role).argv, CommandResult(stdout=archive)
    )
    runner.responses[:0] = answer.responses


def test_rollback_restores_image_and_files(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    for role in (Role.COMPUTE, Role.EXPLORER):
        _with_history(machines, runner, role, "v0.8.0")
    schema = FakeRunner().on(
        schema_command(machines.config, "v0.8.0").argv, CommandResult(stdout=UP_TO_DATE)
    )
    runner.responses[:0] = schema.responses
    result = machines.ff_ops(runner, "rollback", "compute", "explorer")
    assert result.exit_code == 0, result.output
    assert _tags(runner) == [("ffat-compute", "v0.8.0"), ("ffat-explorer", "v0.8.0")]
    assert "deploy/ and images.tag are unchanged" in result.output


def test_rollback_is_refused_when_the_database_is_ahead(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    _with_history(machines, runner, Role.COMPUTE, "v0.8.0")
    ahead = json.dumps({"version": 2, "pending": [], "conflicts": ["V2__b is unknown"]})
    schema = FakeRunner().on(
        schema_command(machines.config, "v0.8.0").argv, CommandResult(stdout=ahead)
    )
    runner.responses[:0] = schema.responses
    result = machines.ff_ops(runner, "rollback", "compute")
    assert result.exit_code == 1 and "V2__b is unknown" in result.output
    assert _tags(runner) == []


def test_rollback_to_needs_one_machine(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    result = machines.ff_ops(_runner(machines), "rollback", "--to", "20251201T000000Z")
    assert result.exit_code == 1 and "give that machine" in result.output


def test_rollback_without_history(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    result = machines.ff_ops(_runner(machines), "rollback", "compute")
    assert result.exit_code == 1 and "no earlier, different deployment" in result.output


def test_plans_hold_every_file_of_the_bundle(deploy_dir: Path) -> None:
    config = local_config(DeployPaths(deploy_dir))
    assert isinstance(plan_role(Role.COMPUTE, Deployed({}), "v1", config), RolePlan)


# --------------------------------------------------------------- up, edit --tag, vm upgrade


def test_up_stops_before_the_services_when_a_machine_is_not_ready(
    deploy_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[str] = []
    monkeypatch.setattr("finkfat_ops.cli._session", lambda _: None)
    monkeypatch.setattr(
        "finkfat_ops.cli._apply_stack", lambda _app, _session, stack, **_: steps.append(str(stack))
    )
    monkeypatch.setattr(
        "finkfat_ops.cli._run_init", lambda _app, _roles: steps.append("init") or False
    )
    monkeypatch.setattr(
        "finkfat_ops.cli._run_deploy", lambda *_, **__: steps.append("deploy") or True
    )
    machines = Machines(deploy_dir)
    result = machines.ff_ops(FakeRunner(), "up")
    assert result.exit_code == 1 and "run ff-ops up again" in result.output
    assert steps == ["net", "storage", "servers", "init"]
    monkeypatch.setattr(
        "finkfat_ops.cli._run_init", lambda _app, _roles: steps.append("init") or True
    )
    assert machines.ff_ops(FakeRunner(), "up").exit_code == 0
    assert steps[-1] == "deploy"


def test_up_checks_the_files_before_creating_anything(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    (deploy_dir / "config" / "stream.yaml").unlink()
    runner = FakeRunner()
    result = machines.ff_ops(runner, "up")
    assert result.exit_code == 1 and "stream.yaml" in result.output
    assert runner.calls == []


def test_edit_can_check_against_a_version_to_come(
    deploy_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VISUAL", "true")
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    runner = _runner(machines)
    result = machines.run(runner, "edit", "engine", "--tag", "v2.0.0")
    assert result.exit_code == 0, result.output
    assert any("fink-fat-engine:v2.0.0 config check" in c.argv[-1] for c in runner.calls)
    assert "next: ff-ops update --tag v2.0.0" in result.output


def test_vm_upgrade_asks_then_checks_the_role(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = _runner(machines)
    upgrade = ("vm", "upgrade", "explorer")
    assert machines.ff_ops(runner, *upgrade, accept=False).exit_code == 1
    assert len(runner.calls) == 1  # what it has, read only
    result = machines.ff_ops(runner, *upgrade)
    assert result.exit_code == 0, result.output
    assert "explorer answers behind Caddy" in result.output


def test_vm_upgrade_refuses_a_machine_whose_deployment_failed(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.fail(Role.EXPLORER, "v2.0.0")
    runner = _runner(machines)
    result = machines.ff_ops(runner, "vm", "upgrade", "explorer")
    assert result.exit_code == 1 and "ff-ops update explorer first" in result.output
    assert len(runner.calls) == 1
