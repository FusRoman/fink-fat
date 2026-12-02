"""Growth of a data volume while it stays in use (``ff-ops volume extend``).

The size wanted is the ``size_gb`` of ``infra.yaml``: the operator raises it, then runs the
command, which

1. takes a Cinder snapshot of the volume (unless told not to), and waits until it is usable;
2. extends the Cinder volume while it stays attached (block storage API
   :data:`~finkfat_ops.volume.EXTEND_API_VERSION`), and waits until Cinder reports the new
   size;
3. grows the ext4 filesystem on the VM with ``resize2fs``, online: the services keep
   running.

The first two steps are skipped when Cinder already reports the size, and growing a
filesystem that already fills its disk changes nothing: a command that stopped half-way
is simply run again. A volume cannot shrink.

Some clouds extend the volume but never tell the hypervisor of a running VM, which keeps
seeing the old size; a reboot from inside the VM does not help, the hypervisor keeps the
disk open. :func:`power_cycle` then stops the VM and starts it again, its services stopped
cleanly first (and, for the database, the stream that writes to it). The containers are
``restart: unless-stopped``: stopped by hand, they wait at boot until the filesystem is
grown and they are started again.

Heat never grows a volume (see :mod:`finkfat_ops.heat.storage`): it would detach it first.

Everything is pure except :func:`wait_extended`, :func:`grow_filesystem` and
:func:`power_cycle`.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from finkfat_ops import migration, upgrade, vm, volume
from finkfat_ops.checks import Finding, Level
from finkfat_ops.config import InfraConfig
from finkfat_ops.deploy import UP_TIMEOUT_S, compose_command
from finkfat_ops.heat.storage import DataVolume
from finkfat_ops.naming import Role
from finkfat_ops.openstack import OpenStackCli, parse_json
from finkfat_ops.runner import Command, Runner
from finkfat_ops.ssh import ssh_command

USABLE_STATUSES = ("in-use", "available")
"""Cinder statuses of a volume that may be extended: attached, or not."""

EXTEND_POLL_S = 5.0
"""Time between two reads of the volume while Cinder extends it."""

EXTEND_ATTEMPTS = 120
"""Reads of the volume before the extension is given up (10 minutes)."""

DEVICE_WAIT_S = 120
"""Seconds the VM is given to see the new size of its disk."""

PROBE_WAIT_S = 15
"""Seconds given to a running VM to see the new size when a power cycle is allowed."""

SERVER_POLL_S = 5.0
"""Time between two reads of the status of a VM being stopped or started."""

SERVER_ATTEMPTS = 60
"""Reads of the status of a VM before it is given up (5 minutes)."""

GIB = 1024**3
"""Bytes in one Cinder "GB" (Cinder counts sizes in GiB)."""

NOT_SEEN_EXIT = 3
"""Exit status of :func:`grow_command` when the VM does not see the new size."""

NOT_MOUNTED_EXIT = 4
"""Exit status of :func:`grow_command` when the volume is not mounted where expected."""


class ExtendError(ValueError):
    """The volume cannot be, or was not, extended."""


class SizeNotSeenError(ExtendError):
    """The running VM does not see the new size of its disk: a power cycle is needed."""


@dataclass(frozen=True)
class Extension:
    """A data volume and the size ``infra.yaml`` asks for.

    Attributes
    ----------
    volume : DataVolume
        The data volume of ``infra.yaml``; its ``size_gb`` is the size wanted.
    volume_id : str
        ID of the Cinder volume.
    current_gb : int
        Its size, as Cinder reported it.
    status : str
        Its Cinder status, one of :data:`USABLE_STATUSES`.
    mount : str
        Where it is mounted on its VM.
    """

    volume: DataVolume
    volume_id: str
    current_gb: int
    status: str
    mount: str

    @property
    def target_gb(self) -> int:
        """Size wanted, from ``infra.yaml``."""
        return self.volume.size_gb

    @property
    def grows(self) -> bool:
        """Whether Cinder still has to extend the volume."""
        return self.current_gb < self.target_gb

    @property
    def attached(self) -> bool:
        """Whether the volume is attached to its VM (its filesystem can then be grown)."""
        return self.status == "in-use"


def plan_extension(data: DataVolume, info: volume.VolumeInfo, mount: str) -> Extension:
    """Check that a volume may be brought to the size of ``infra.yaml`` (pure).

    Parameters
    ----------
    data : DataVolume
        The data volume of ``infra.yaml``.
    info : VolumeInfo
        The Cinder volume carrying its name.
    mount : str
        Its mount point on the VM.

    Returns
    -------
    Extension
        What to do; ``grows`` is false when Cinder already reports the size.

    Raises
    ------
    ExtendError
        The volume is busy or in error, or ``infra.yaml`` asks for less than its size.
    """
    if info.status not in USABLE_STATUSES:
        hint = (
            "a previous extension failed: the data is intact, but only the cloud's support "
            "can reset its status"
            if info.status.startswith("error")
            else f"wait until it is {' or '.join(USABLE_STATUSES)}, then run the command again"
        )
        raise ExtendError(f"{data.name} is {info.status or 'in an unknown state'}: {hint}")
    if info.size_gb > data.size_gb:
        raise ExtendError(
            f"{data.name} is {info.size_gb} GB and infra.yaml asks for {data.size_gb} GB: "
            f"a volume cannot shrink; raise size_gb to {info.size_gb} or more"
        )
    return Extension(data, info.id, info.size_gb, info.status, mount)


def quota_findings(
    quotas: Iterable[volume.Quota], extension: Extension, *, snapshot: bool
) -> list[Finding]:
    """Check that the extension, and its snapshot, fit in the project's quotas (pure).

    The quotas are shared by everyone in the project. Cinder may count a snapshot as disk
    space as large as its volume; an unknown quota is not an error, the cloud decides.

    Parameters
    ----------
    quotas : Iterable[Quota]
        Quotas of the project.
    extension : Extension
        The planned extension.
    snapshot : bool
        Whether a snapshot is taken first.
    """
    quotas = list(quotas)
    needed = {"gigabytes": extension.target_gb - extension.current_gb}
    if snapshot:
        needed = {"snapshots": 1, "gigabytes": needed["gigabytes"] + extension.current_gb}
    short = volume.short_quotas(quotas, needed)
    if short:
        return [
            Finding(
                Level.ERROR,
                f"no room: {quota.resource} quota {quota.used}/{quota.limit}, {need} needed",
                "ask for a larger quota"
                + (", or ff-ops volume snapshots --prune" if snapshot else ""),
            )
            for quota, need in short
        ]
    shown = next((q for q in quotas if q.resource == "gigabytes"), None)
    used = f"{shown.used}/{shown.limit} GB used" if shown else "quota unknown"
    growth = extension.target_gb - extension.current_gb
    what = f"{growth} GB" + (f" + a snapshot of {extension.current_gb} GB" if snapshot else "")
    return [Finding(Level.OK, f"room for {what} ({used})")]


def grow_command(config: Path, extension: Extension, wait_s: int = DEVICE_WAIT_S) -> Command:
    """Grow the filesystem of an attached volume to the size of its disk, on its VM.

    The VM is given ``wait_s`` seconds to see the new size of the disk. The filesystem is
    only grown if it is the one mounted where expected; its new size is printed (``df``).

    Exits with :data:`NOT_SEEN_EXIT` when the VM does not see the size, and with
    :data:`NOT_MOUNTED_EXIT` when the volume is not mounted.
    """
    device = shlex.quote(volume.device_path(extension.volume_id))
    mount = shlex.quote(extension.mount)
    wanted = extension.target_gb * GIB
    script = (
        f"have=0; for _ in $(seq {wait_s}); do "
        f"have=$(sudo blockdev --getsize64 {device} 2>/dev/null || echo 0); "
        f'[ "$have" -ge {wanted} ] && break; sleep 1; done; '
        f'[ "$have" -ge {wanted} ] || {{ echo "the machine sees $have bytes on {device}, '
        f'{wanted} expected" >&2; exit {NOT_SEEN_EXIT}; }}; '
        f'[ "$(findmnt -n -o SOURCE {mount})" = "$(readlink -f {device})" ] || '
        f"{{ echo {device} is not mounted on {mount} >&2; exit {NOT_MOUNTED_EXIT}; }}; "
        f"sudo resize2fs {device} >&2 && "
        f"df -h --output=size,used,avail,pcent {mount} | tail -n 1"
    )
    return ssh_command(config, extension.volume.role, (script,), timeout_s=wait_s + 300.0)


def stopped_first(role: Role) -> tuple[Role, ...]:
    """Machines whose services must stop before those of ``role``, and start after (pure).

    The stream writes to the database: it stops before Postgres, as for a migration.
    """
    return (Role.COMPUTE,) if role == Role.DB else ()


# ----------------------------------------------------------------------------------- I/O


def wait_extended(
    runner: Runner, cli: OpenStackCli, extension: Extension, sleep: Callable[[float], None]
) -> None:
    """Wait until Cinder reports the volume at its new size (I/O).

    Raises
    ------
    ExtendError
        The extension failed, or did not end within :data:`EXTEND_ATTEMPTS`.
    """
    status = ""
    for _ in range(EXTEND_ATTEMPTS):
        found = volume.parse_volume_show(
            parse_json(runner.run(volume.show_command(cli, extension.volume_id)))
        )
        status = found.status if found else ""
        if found and found.size_gb >= extension.target_gb and status in USABLE_STATUSES:
            return
        if status.startswith("error"):
            raise ExtendError(
                f"Cinder could not extend {extension.volume.name} (status {status}): the data "
                "is intact, but only the cloud's support can reset its status; the cloud may "
                "not allow extending an attached volume"
            )
        sleep(EXTEND_POLL_S)
    raise ExtendError(
        f"{extension.volume.name} is still {status or 'unreadable'}: check it with "
        f"ff-ops volume list, then run the command again"
    )


def grow_filesystem(
    runner: Runner, config: Path, extension: Extension, wait_s: int = DEVICE_WAIT_S
) -> str:
    """Grow the filesystem of the volume on its VM, and return its ``df`` line (I/O).

    Parameters
    ----------
    runner : Runner
        Runs the commands.
    config : Path
        Generated ``ssh_config``.
    extension : Extension
        The volume.
    wait_s : int
        Seconds the VM is given to see the new size.

    Raises
    ------
    SizeNotSeenError
        The VM does not see the new size.
    ExtendError
        The volume is not mounted, or ``resize2fs`` failed; the message says what to do.
    CommandError
        The machine could not be reached, or did not answer in time.
    """
    role = extension.volume.role
    result = runner.run(grow_command(config, extension, wait_s), check=False)
    if result.ok:
        return result.stdout.strip()
    stderr = result.stderr.strip()
    if result.returncode == NOT_SEEN_EXIT:
        others = "".join(f" (and of {other})" for other in stopped_first(role))
        raise SizeNotSeenError(
            f"{stderr}\nthe hypervisor did not pass the new size to the running VM: run the "
            f"command again with --power-cycle, which stops the services of {role}{others} "
            "cleanly, stops the VM and starts it again (a few minutes). A reboot from inside "
            "the VM is not enough: the hypervisor keeps the disk open"
        )
    if result.returncode == NOT_MOUNTED_EXIT:
        hint = f"mount it first (it is in /etc/fstab: ff-ops vm reboot {role}), then run it again"
    else:
        hint = f"check the machine: ff-ops ssh {role}"
    raise ExtendError(f"{stderr}\n{hint}")


def _wait_server(  # noqa: PLR0913 (I/O dependencies, keyword-only)
    runner: Runner,
    cli: OpenStackCli,
    env: str,
    role: Role,
    wanted: str,
    *,
    sleep: Callable[[float], None],
) -> None:
    """Wait until Nova reports a VM in the status ``wanted`` (I/O).

    Raises
    ------
    ExtendError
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
    raise ExtendError(f"the {role} VM is {status or 'unreadable'}, not {wanted}: ff-ops vm list")


def power_cycle(  # noqa: PLR0913 (I/O dependencies, keyword-only)
    runner: Runner,
    cli: OpenStackCli,
    config: Path,
    extension: Extension,
    infra: InfraConfig,
    *,
    echo: Callable[[str], None],
    sleep: Callable[[float], None],
) -> str:
    """Stop the VM of the volume and start it again, then grow its filesystem (I/O).

    The services are stopped cleanly first: the stream of the compute before the database
    (:func:`stopped_first`), then Postgres, which must exit cleanly (its UNLOGGED tables
    only survive a clean shutdown), then the rest of the machine. They are started again
    whatever happens.

    Returns
    -------
    str
        The ``df`` line of the grown filesystem.

    Raises
    ------
    ExtendError
        The VM did not stop or start, or the filesystem could not be grown.
    CommandError
        A step failed (everything was started again, as far as possible).
    """
    role = extension.volume.role
    others = stopped_first(role)
    boot_id = runner.run(upgrade.boot_id_command(config, role)).stdout.strip()
    stopped = False
    try:
        if Role.COMPUTE in others:
            echo("  stop the stream (compute)")
            runner.run(migration.stop_stream_command(config))
        if role == Role.DB:
            echo("  stop Postgres, cleanly")
            runner.run(migration.stop_postgres_command(config))
        echo(f"  docker compose stop ({role})")
        runner.run(compose_command(config, role, "stop", timeout_s=UP_TIMEOUT_S))
        echo(f"  stop the {role} VM")
        runner.run(vm.power_command(cli, infra.env, role, vm.Power.STOP))
        stopped = True
        _wait_server(runner, cli, infra.env, role, "SHUTOFF", sleep=sleep)
        echo(f"  start the {role} VM")
        runner.run(vm.power_command(cli, infra.env, role, vm.Power.START))
        _wait_server(runner, cli, infra.env, role, "ACTIVE", sleep=sleep)
        upgrade.wait_for_reboot(runner, config, role, boot_id, sleep)
        echo("  grow the filesystem")
        line = grow_filesystem(runner, config, extension)
    except BaseException:  # Ctrl-C too: the services must not stay stopped
        echo("  failed: start everything again")
        if stopped:
            runner.run(vm.power_command(cli, infra.env, role, vm.Power.START), check=False)
        for machine in (role, *others):
            runner.run(upgrade.start_command(config, machine, infra), check=False)
        raise
    for machine in (role, *others):
        echo(f"  docker compose up -d ({machine})")
        runner.run(upgrade.start_command(config, machine, infra))
    return line
