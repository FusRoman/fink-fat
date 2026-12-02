"""Tests of finkfat_ops.upgrade (``ff-ops vm upgrade``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.naming import Role
from finkfat_ops.runner import CommandError, CommandResult, FakeRunner
from finkfat_ops.upgrade import (
    REBOOT_ATTEMPTS,
    boot_id_command,
    reboot_command,
    reboot_needed_command,
    start_command,
    upgrade_command,
    upgrade_role,
)

CONFIG = Path("/c")


def _run(deploy_dir: Path, runner: FakeRunner, role: Role = Role.DB) -> list[float]:
    slept: list[float] = []
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    upgrade_role(runner, CONFIG, role, infra, echo=lambda _: None, sleep=slept.append)
    return slept


def _boot(runner: FakeRunner, value: str, times: int | None = None, code: int = 0) -> FakeRunner:
    answer = CommandResult(returncode=code, stdout=value)
    return runner.on(boot_id_command(CONFIG, Role.DB).argv, answer, times=times)


def _scripts(runner: FakeRunner) -> list[str]:
    return [call.argv[-1] for call in runner.calls]


def test_without_reboot_the_services_are_stopped_then_started(deploy_dir: Path) -> None:
    runner = _boot(FakeRunner(), "a\n").on(["ssh"], CommandResult())
    assert _run(deploy_dir, runner) == []
    scripts = _scripts(runner)
    assert scripts[1].endswith("docker compose stop")
    assert scripts[2] == "sudo dnf -y --refresh upgrade"
    assert scripts[-1].endswith("docker compose up -d")
    assert not any("reboot" in script for script in scripts)


def test_reboot_waits_for_another_boot(deploy_dir: Path) -> None:
    runner = _boot(FakeRunner(), "old\n", times=2)  # before, then still shutting down
    _boot(runner, "", times=1, code=255)  # unreachable
    _boot(runner, "new\n")
    runner.on(reboot_needed_command(CONFIG, Role.DB).argv, CommandResult(returncode=1))
    runner.on(reboot_command(CONFIG, Role.DB).argv, CommandResult(returncode=255))
    runner.on(["ssh"], CommandResult())
    assert len(_run(deploy_dir, runner)) == 3
    assert _scripts(runner)[-1].endswith("docker compose up -d")


def test_a_machine_that_does_not_come_back_is_an_error(deploy_dir: Path) -> None:
    runner = _boot(FakeRunner(), "old\n")
    runner.on(reboot_needed_command(CONFIG, Role.DB).argv, CommandResult(returncode=1))
    runner.on(["ssh"], CommandResult())
    with pytest.raises(ValueError, match="did not come back"):
        _run(deploy_dir, runner)
    assert sum("boot_id" in s for s in _scripts(runner)) == REBOOT_ATTEMPTS + 1


def test_the_services_are_started_again_after_a_failed_upgrade(deploy_dir: Path) -> None:
    runner = _boot(FakeRunner(), "a\n")
    runner.on(upgrade_command(CONFIG, Role.DB).argv, CommandResult(returncode=1, stderr="no net"))
    runner.on(["ssh"], CommandResult())
    with pytest.raises(CommandError, match="no net"):
        _run(deploy_dir, runner)
    assert _scripts(runner)[-1].endswith("docker compose up -d")


def test_start_waits_for_the_data_volume(deploy_dir: Path) -> None:
    infra = load_deployment(DeployPaths(deploy_dir)).infra
    assert "mountpoint -q /srv/pgdata" in start_command(CONFIG, Role.DB, infra).argv[-1]
    assert "mountpoint" not in start_command(CONFIG, Role.EXPLORER, infra).argv[-1]
