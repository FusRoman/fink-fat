"""System packages of the machines (``ff-ops vm upgrade``).

Security updates are installed every night by ``dnf-automatic``; this installs everything
else and reboots when needed. The containers are stopped first, cleanly (the stream flushes
its outbox, Postgres checkpoints: its UNLOGGED tables only survive a clean shutdown), since an
upgrade of Docker would otherwise stop them without their grace period. They are started again
whatever happens, and the role's health checks decide.

Everything is pure except :func:`upgrade_role` and the waits for a machine
(:func:`wait_for_reboot`, :func:`wait_server_status`), shared with the other operations on
a VM.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path

from finkfat_ops import vm
from finkfat_ops.config import InfraConfig
from finkfat_ops.deploy import UP_TIMEOUT_S, compose_command, compose_script
from finkfat_ops.naming import Role
from finkfat_ops.openstack import OpenStackCli, parse_json
from finkfat_ops.runner import Command, CommandError, Runner
from finkfat_ops.ssh import ssh_command

UPGRADE_TIMEOUT_S = 1800.0
"""Longest ``dnf upgrade``."""

REBOOT_POLL_S = 10.0
"""Time between two attempts to reach a rebooting machine."""

REBOOT_ATTEMPTS = 60
"""Attempts before a rebooting machine is given up (10 minutes)."""

SERVER_POLL_S = 5.0
"""Time between two reads of the status of a VM being stopped or started."""

SERVER_ATTEMPTS = 60
"""Reads of the status of a VM before it is given up (5 minutes)."""


def boot_id_command(config: Path, role: Role) -> Command:
    """Read the identifier of the current boot (pure)."""
    script = "cat /proc/sys/kernel/random/boot_id"
    return ssh_command(config, role, (script,), timeout_s=30.0)


def upgrade_command(config: Path, role: Role) -> Command:
    """Install every package update (pure)."""
    script = "sudo dnf -y --refresh upgrade"
    return ssh_command(config, role, (script,), timeout_s=UPGRADE_TIMEOUT_S)


def reboot_needed_command(config: Path, role: Role) -> Command:
    """Exit with status 0 when no reboot is needed (``dnf needs-restarting -r``) (pure)."""
    return ssh_command(config, role, ("sudo dnf -q needs-restarting -r",), timeout_s=120.0)


def reboot_command(config: Path, role: Role) -> Command:
    """Reboot a machine (pure); ``ssh`` usually reports the connection it loses."""
    return ssh_command(config, role, ("sudo systemctl reboot",), timeout_s=30.0)


def start_command(config: Path, role: Role, infra: InfraConfig) -> Command:
    """Start the containers once Docker answers and the data volume is mounted (pure).

    Without the mount check, Postgres could start on an empty directory of the boot disk.
    """
    volume = infra.roles.of(role).volume
    ready = "docker info >/dev/null 2>&1"
    if volume is not None:
        ready += f" && mountpoint -q {shlex.quote(volume.mount)}"
    script = (
        # Docker may not have started, if the volume it waits for was late.
        "sudo systemctl start docker; "
        f"for _ in $(seq 60); do {{ {ready}; }} && ok=1 && break; sleep 2; done; "
        f'test -n "$ok" && {compose_script("up", "-d")}'
    )
    return ssh_command(config, role, (script,), timeout_s=UP_TIMEOUT_S)


def wait_for_reboot(
    runner: Runner, config: Path, role: Role, before: str, sleep: Callable[[float], None]
) -> None:
    """Wait until the machine answers with another boot identifier (I/O).

    Raises
    ------
    ValueError
        It did not within :data:`REBOOT_ATTEMPTS`.
    """
    for _ in range(REBOOT_ATTEMPTS):
        sleep(REBOOT_POLL_S)
        try:
            result = runner.run(boot_id_command(config, role), check=False)
        except CommandError:
            continue
        if result.ok and result.stdout.strip() not in ("", before):
            return
    raise ValueError(f"{role} did not come back after its reboot: ff-ops vm console {role}")


def wait_server_status(  # noqa: PLR0913 (I/O dependencies, keyword-only)
    runner: Runner,
    cli: OpenStackCli,
    env: str,
    role: Role,
    wanted: str,
    *,
    sleep: Callable[[float], None],
) -> None:
    """Wait until Nova reports a VM in the status ``wanted``, e.g. ``SHUTOFF`` (I/O).

    Raises
    ------
    ValueError
        It is in error, or not in that status within :data:`SERVER_ATTEMPTS`.
    """
    status = ""
    for _ in range(SERVER_ATTEMPTS):
        status = vm.parse_status(parse_json(runner.run(vm.show_command(cli, env, role))))
        if status == wanted:
            return
        if status == "ERROR":
            break
        sleep(SERVER_POLL_S)
    raise ValueError(f"the {role} VM is {status or 'unreadable'}, not {wanted}: ff-ops vm list")


def upgrade_role(  # noqa: PLR0913 (I/O dependencies, keyword-only)
    runner: Runner,
    config: Path,
    role: Role,
    infra: InfraConfig,
    *,
    echo: Callable[[str], None],
    sleep: Callable[[float], None],
) -> None:
    """Upgrade a machine, reboot it if needed, and start its containers again (I/O).

    Raises
    ------
    CommandError
        A step failed (the containers were started again, if the machine answers).
    ValueError
        The machine did not come back after its reboot.
    """
    boot_id = runner.run(boot_id_command(config, role)).stdout.strip()
    echo("  docker compose stop")
    try:
        runner.run(compose_command(config, role, "stop", timeout_s=UP_TIMEOUT_S))
        echo("  dnf upgrade")
        runner.run(upgrade_command(config, role))
        # Any other status (the plugin missing…) also counts as "needed": the safe side.
        if not runner.run(reboot_needed_command(config, role), check=False).ok:
            echo("  reboot")
            runner.run(reboot_command(config, role), check=False)
            wait_for_reboot(runner, config, role, boot_id, sleep)
        else:
            echo("  no reboot needed")
    except BaseException:  # Ctrl-C too: the services must not stay stopped
        echo("  failed: docker compose up -d")
        runner.run(start_command(config, role, infra), check=False)
        raise
    echo("  docker compose up -d")
    runner.run(start_command(config, role, infra))
