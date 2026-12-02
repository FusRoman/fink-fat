"""Tests of finkfat_ops.replace and of ``ff-ops vm replace``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from finkfat_ops import cli as cli_module
from finkfat_ops import infra, replace, upgrade
from finkfat_ops.access import AccessState
from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.heat.servers import NET_OUTPUTS
from finkfat_ops.naming import Role, Stack
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.replace import (
    ReplaceError,
    Replacement,
    Retirement,
    forget_record,
    has_vm,
    load_record,
    retire_vm,
    save_record,
    servers_specs,
    without_vm,
)
from finkfat_ops.runner import CommandResult, FakeRunner
from finkfat_ops.stack import StackInfo

CONFIG = Path("/c")
OS = ["openstack", "--os-cloud", "test-cloud"]
CLI = OpenStackCli(cloud="test-cloud", binary="openstack")
UPSTREAM = {name: f"{name}-value" for name in NET_OUTPUTS} | {
    "vol_engine_id": "engine-volume-id-000000",
    "vol_pgdata_id": "pgdata-volume-id-000000",
}


ENGINE = "ffat-prod-vol-engine"


def _stack(**outputs: str) -> StackInfo:
    return StackInfo("ffat-prod-servers", "UPDATE_COMPLETE", "", outputs=outputs)


# ---------------------------------------------------------------------------------- pure


def test_without_vm_only_disables_that_role(deploy_dir: Path) -> None:
    deployment = load_deployment(DeployPaths(deploy_dir))
    changed = without_vm(deployment, Role.COMPUTE)
    assert not changed.infra.roles.compute.enabled
    assert changed.infra.roles.db.enabled and changed.infra.roles.explorer.enabled
    assert deployment.infra.roles.compute.enabled  # the configuration itself is untouched


def test_only_the_resources_of_the_role_change(deploy_dir: Path) -> None:
    deployment = load_deployment(DeployPaths(deploy_dir))
    specs = servers_specs(deployment, Role.COMPUTE, UPSTREAM)
    assert specs.resources == {"port_compute", "root_compute", "server_compute", "attach_compute"}
    assert specs.protected == {"server_compute", "attach_compute"}
    explorer = servers_specs(deployment, Role.EXPLORER, UPSTREAM)
    assert "fip_explorer_assoc" in explorer.resources  # the bastion keeps its address
    assert "attach_explorer" not in explorer.resources  # no data volume


def test_a_disabled_role_has_no_vm_to_replace(deploy_dir: Path) -> None:
    deployment = without_vm(load_deployment(DeployPaths(deploy_dir)), Role.DB)
    with pytest.raises(ReplaceError, match="disabled"):
        servers_specs(deployment, Role.DB, UPSTREAM)


def test_has_vm_reads_the_stack_outputs() -> None:
    assert has_vm(_stack(server_compute_id="s1"), Role.COMPUTE)
    assert not has_vm(_stack(server_db_id="s2"), Role.COMPUTE)
    assert not has_vm(None, Role.COMPUTE)


def test_the_record_survives_until_forgotten(tmp_path: Path) -> None:
    assert load_record(tmp_path, Role.DB) is None
    save_record(tmp_path / "state", Replacement(Role.DB, "v1.1.0", deleted=True))
    assert load_record(tmp_path / "state", Role.DB) == Replacement(Role.DB, "v1.1.0", True)
    forget_record(tmp_path / "state", Role.DB)
    assert load_record(tmp_path / "state", Role.DB) is None
    (tmp_path / "replace-db.json").write_text("{", encoding="utf-8")
    with pytest.raises(ReplaceError, match="unreadable"):
        load_record(tmp_path, Role.DB)


# ------------------------------------------------------------------------ retire_vm (I/O)


def _session(deploy_dir: Path, runner: FakeRunner) -> infra.InfraSession:
    return infra.InfraSession(
        deployment=load_deployment(DeployPaths(deploy_dir)),
        paths=DeployPaths(deploy_dir),
        cli=CLI,
        runner=runner,
        echo=lambda _: None,
        confirm=lambda _: True,
    )


def _machines(role: Role, server_status: str = "SHUTOFF", nova_stop: int = 0) -> FakeRunner:
    show = [*CLI.command("server", "show").argv[:5]]
    return (
        FakeRunner()
        .on(upgrade.boot_id_command(CONFIG, role).argv, CommandResult(stdout="old\n"))
        .on(
            [*OS, "--os-volume-api-version", "3.66", "volume", "snapshot", "create"],
            CommandResult(stdout='{"id": "s1", "status": "available"}'),
        )
        .on([*CLI.command("server", "stop").argv[:5]], CommandResult(returncode=nova_stop))
        .on(show, CommandResult(stdout=json.dumps({"status": server_status})))
        .on(["ssh"], CommandResult())
        .on(["openstack"], CommandResult())
    )


@pytest.fixture
def deleted(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []
    monkeypatch.setattr(replace, "delete_vm", lambda session, specs: calls.append(specs))
    return calls


def _retire(deploy_dir: Path, runner: FakeRunner, retirement: Retirement) -> None:
    session = _session(deploy_dir, runner)
    specs = servers_specs(session.deployment, retirement.role, UPSTREAM)
    retire_vm(session, specs, retirement, echo=lambda _: None, sleep=lambda _: None)


def _texts(runner: FakeRunner) -> list[str]:
    return [" ".join(call.argv) for call in runner.calls]


def _first(texts: list[str], part: str) -> int:
    return next(i for i, text in enumerate(texts) if part in text)


def test_the_database_is_retired_after_a_clean_stop(deploy_dir: Path, deleted: list[Any]) -> None:
    runner = _machines(Role.DB)
    _retire(deploy_dir, runner, Retirement(Role.DB, CONFIG, True, ("v1", "snap")))
    texts = _texts(runner)
    order = [
        _first(texts, "docker compose stop stream"),
        _first(texts, "docker compose stop postgres"),
        _first(texts, "snapshot create"),
        _first(texts, "server stop"),
        _first(texts, "server show"),
    ]
    assert order == sorted(order)
    assert len(deleted) == 1


def test_a_machine_that_does_not_answer_is_retired_all_the_same(
    deploy_dir: Path, deleted: list[Any]
) -> None:
    runner = _machines(Role.COMPUTE, nova_stop=1)  # already off, or in error
    _retire(deploy_dir, runner, Retirement(Role.COMPUTE, CONFIG, False, None))
    assert not any(call.argv[0] == "ssh" for call in runner.calls)
    assert not any("snapshot" in text for text in _texts(runner))
    assert len(deleted) == 1


def test_a_failure_before_the_deletion_starts_everything_again(
    deploy_dir: Path, deleted: list[Any]
) -> None:
    runner = _machines(Role.DB, server_status="ERROR")
    with pytest.raises(ValueError, match="ERROR"):
        _retire(deploy_dir, runner, Retirement(Role.DB, CONFIG, True, None))
    texts = _texts(runner)
    failed = _first(texts, "server show")
    assert _first(texts, "server start") > failed
    started = [t for t in texts[failed:] if "docker compose up -d" in t]
    assert ["ffat-db" in started[0], "ffat-compute" in started[1]] == [True, True]
    assert deleted == []


# ---------------------------------------------------------------------- the command


class Flow:
    """``ff-ops vm replace`` with the cloud and the machines replaced by recorders."""

    def __init__(self, deploy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.dir = deploy_dir
        self.state = deploy_dir / ".state"
        self.state.mkdir(exist_ok=True)
        (self.state / "ssh_config").write_text("Host x\n", encoding="utf-8")
        self.events: list[str] = []
        self.has_vm = True
        self.init_ok = True
        self.interrupted = False
        self.deployed_tag = "v1.1.0"
        self.runner = (
            FakeRunner()
            .on(
                ["openstack", "--os-cloud", "test-cloud", "token", "issue"],
                CommandResult(stdout='{"project_id": "p1"}'),
            )
            .on(
                ["openstack", "--os-cloud", "test-cloud", "project", "show"],
                CommandResult(stdout='{"id": "p1", "name": "test-project"}'),
            )
            .on(
                [*OS, "volume", "list", "--name"],
                CommandResult(stdout=json.dumps([{"ID": "v1", "Name": ENGINE, "Size": 210}])),
            )
            .on(["openstack"], CommandResult(stdout="[]"))
            .on(["ssh"], CommandResult())
        )
        patches: dict[tuple[Any, str], Any] = {
            (infra, "upstream_outputs"): lambda session: UPSTREAM,
            (infra, "get_stack"): self._stack,
            (infra, "write_ssh_access"): lambda *a: self.events.append("forget host key"),
            (replace, "retire_vm"): self._retire,
            (replace, "create_vm"): self._create,
            (upgrade, "wait_for_reboot"): lambda *a: self.events.append("ssh answers"),
            (cli_module, "_running_tag"): lambda *a, **k: self.deployed_tag,
            (cli_module, "_run_init"): self._init,
            (cli_module, "_run_deploy"): self._deploy,
            (cli_module.deploy_ops, "role_findings"): lambda context, role: [],
        }
        for (target, name), value in patches.items():
            monkeypatch.setattr(target, name, value)

    def _stack(self, session: infra.InfraSession, name: str) -> StackInfo:
        return _stack(server_compute_id="old") if self.has_vm else _stack()

    def _retire(self, session, specs, retirement, *, echo, sleep) -> None:
        self.events.append(f"retire stop={retirement.stop} snapshot={bool(retirement.snapshot)}")
        self.has_vm = False

    def _create(self, session, specs) -> StackInfo:
        self.events.append("create")
        self.has_vm = True
        return _stack(server_compute_id="new")

    def _init(self, app_ctx: AppContext, roles: list[Role]) -> bool:
        self.events.append(f"init {roles[0]}")
        if self.interrupted:
            raise KeyboardInterrupt
        return self.init_ok

    def _deploy(self, app_ctx: AppContext, roles: list[Role], tag: str, *, yes: bool) -> bool:
        self.events.append(f"deploy {roles[0]} {tag}")
        return True

    def run(self, *options: str, typed: str = "ffat-prod-compute", role: str = "compute"):
        context = AppContext(
            paths=DeployPaths(self.dir),
            runner=self.runner,
            openstack_binary="openstack",
            prompt=lambda _: typed,
            sleep=lambda _: None,
        )
        return CliRunner().invoke(app, ["vm", "replace", role, *options], obj=context)


@pytest.fixture
def flow(deploy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Flow:
    return Flow(deploy_dir, monkeypatch)


def test_the_vm_is_replaced_and_its_version_deployed_again(flow: Flow) -> None:
    result = flow.run()
    assert result.exit_code == 0, result.output
    assert flow.events == [
        "retire stop=True snapshot=True",
        "create",
        "forget host key",
        "ssh answers",
        "init compute",
        "deploy compute v1.1.0",
    ]
    assert "compute replaced, running v1.1.0" in result.output
    assert load_record(flow.state, Role.COMPUTE) is None


def test_the_vm_name_must_be_typed(flow: Flow) -> None:
    result = flow.run(typed="yes")
    assert result.exit_code == 1
    assert flow.events == []
    assert load_record(flow.state, Role.COMPUTE) is None


def test_options_reach_the_retirement(flow: Flow) -> None:
    assert flow.run("--no-stop", "--no-snapshot").exit_code == 0
    assert flow.events[0] == "retire stop=False snapshot=False"


def test_a_replacement_resumes_after_the_deletion(flow: Flow) -> None:
    save_record(flow.state, Replacement(Role.COMPUTE, "v1.0.0", deleted=True))
    flow.has_vm = False
    result = flow.run(typed="")  # nothing to confirm any more
    assert result.exit_code == 0, result.output
    assert "already deleted" in result.output
    assert flow.events[0] == "create"
    assert "deploy compute v1.0.0" in flow.events  # the version recorded, not read again


def test_a_vm_that_is_not_ready_keeps_the_record(flow: Flow) -> None:
    flow.init_ok = False
    result = flow.run()
    assert result.exit_code == 1
    assert "resumes from here" in result.output
    assert load_record(flow.state, Role.COMPUTE) == Replacement(Role.COMPUTE, "v1.1.0", True)


def test_without_vm_there_is_nothing_to_replace(flow: Flow) -> None:
    flow.has_vm = False
    result = flow.run()
    assert result.exit_code == 1
    assert "no compute VM" in result.output


def test_the_stack_without_the_vm_is_what_heat_receives(deploy_dir: Path) -> None:
    deployment = load_deployment(DeployPaths(deploy_dir))
    specs = servers_specs(deployment, Role.DB, UPSTREAM)
    full = infra.build_stack_spec(Stack.SERVERS, deployment, AccessState(), upstream=UPSTREAM)
    assert specs.full.template == full.template
    assert "server_db" not in specs.without.template["resources"]
    assert specs.without.parameters == full.parameters


def test_ctrl_c_says_how_to_resume(flow: Flow) -> None:
    flow.interrupted = True
    result = flow.run()
    assert result.exit_code == 130
    assert "run `ff-ops vm replace compute` again to resume" in result.output
    assert load_record(flow.state, Role.COMPUTE) == Replacement(Role.COMPUTE, "v1.1.0", True)
