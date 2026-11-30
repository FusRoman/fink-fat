"""Restore of the database from a Cinder snapshot (``ff-ops db restore``).

The volume in use is never modified: a new one is created from the snapshot and takes its
place, name included. The replaced one is renamed and kept.

1. create the volume from the snapshot, while everything still runs, and preview both stacks:
   anything but the swap of the data volume is refused;
2. stop the stream, the explorer and Postgres; unmount the volume;
3. rename both volumes;
4. ``storage`` adopts the new volume, ``servers`` attaches it in place of the old one;
5. mount it and start Postgres;
6. start the last version that suits the restored schema.

Which volume is in use is read in the ``servers`` stack (by ID), so an interrupted restore is
recognised (:func:`next_stage`) and continued by running the same command again. A failure
before step 3 starts everything again on the old volume.

Decisions and commands are pure; the functions that run something say so.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from finkfat_ops import deploy, infra, naming, schema, upgrade, volume
from finkfat_ops.access import AccessState
from finkfat_ops.checks import Level
from finkfat_ops.fink_config import Deployed
from finkfat_ops.heat.cloud_init import MOUNT_SCRIPT_PATH
from finkfat_ops.heat.servers import attachment_resource, server_resource
from finkfat_ops.heat.storage import Adoption, DataVolume, data_volumes, resolve_adoptions
from finkfat_ops.naming import Role, Stack
from finkfat_ops.openstack import parse_json
from finkfat_ops.runner import Command, CommandError, Runner, run_quietly
from finkfat_ops.ssh import ssh_command
from finkfat_ops.volume import SnapshotInfo, VolumeDetail

VOLUME_POLL_S = 5.0
"""Time between two reads of the state of a volume."""

VOLUME_ATTEMPTS = 360
"""Reads of the state of a volume before it is given up (30 minutes)."""

DEVICE_WAIT_S = 120
"""Longest wait for an attached volume to appear on the machine."""


class RestoreError(ValueError):
    """The restore cannot start, or stopped midway."""


# ------------------------------------------------------------------------------ stages


class Stage(StrEnum):
    """What is left to do."""

    CREATE = "create the volume"
    SWAP = "swap the volumes"
    STACKS = "update the stacks"
    MOUNT = "mount the volume"


@dataclass(frozen=True)
class Progress:
    """Where a restore stands.

    Attributes
    ----------
    stage : Stage
        Next thing to do.
    in_use : VolumeDetail
        Volume attached to the db, according to the ``servers`` stack.
    restored : VolumeDetail | None
        Volume created from the snapshot, once it exists.
    """

    stage: Stage
    in_use: VolumeDetail
    restored: VolumeDetail | None = None


def next_stage(
    snapshot_id: str,
    in_use: VolumeDetail,
    named: VolumeDetail | None,
    restoring: VolumeDetail | None,
    *,
    mounted: bool,
) -> Progress:
    """Recognise a restore already started (pure).

    Parameters
    ----------
    snapshot_id : str
        Snapshot asked for.
    in_use : VolumeDetail
        Volume attached to the db, according to the ``servers`` stack.
    named : VolumeDetail | None
        Volume carrying the name of the data volume.
    restoring : VolumeDetail | None
        Volume carrying the temporary name of a restore.
    mounted : bool
        ``in_use`` is mounted on the db.

    Raises
    ------
    RestoreError
        The volumes belong to another restore: guessing could swap the wrong one.
    """
    for candidate in (restoring, named if named and named.id != in_use.id else None):
        if candidate is not None and candidate.snapshot_id != snapshot_id:
            raise RestoreError(
                f"{candidate.name} ({candidate.id}) comes from another snapshot "
                f"({candidate.snapshot_id or 'none'}): a restore was left unfinished; finish it, "
                "or check that volume and rename or delete it"
            )
    if restoring is not None:
        if named is not None and named.id != in_use.id:
            raise RestoreError(
                f"both {named.name} ({named.id}) and {restoring.name} ({restoring.id}) were "
                "restored: check which one to keep"
            )
        return Progress(Stage.SWAP, in_use, restoring)
    if named is None:
        raise RestoreError(f"no volume has the name of {in_use.name} ({in_use.id})")
    if named.id != in_use.id:
        return Progress(Stage.STACKS, in_use, named)
    if in_use.snapshot_id == snapshot_id and not mounted:
        return Progress(Stage.MOUNT, in_use, in_use)
    return Progress(Stage.CREATE, in_use)


def choose_snapshot(snapshots: Sequence[SnapshotInfo], wanted: str) -> SnapshotInfo:
    """Find a usable snapshot of the database by its name or ID (pure).

    Raises
    ------
    RestoreError
        There is none, or several share that name.
    """
    usable = [s for s in snapshots if s.role == Role.DB and s.status == "available"]
    found = [s for s in usable if wanted in (s.name, s.id)]
    if len(found) == 1:
        return found[0]
    if found:
        raise RestoreError(f"{len(found)} snapshots are called {wanted}: give the ID")
    names = ", ".join(s.name for s in usable) or "none"
    raise RestoreError(
        f"no usable snapshot of the database is called {wanted} (there are: {names})"
    )


# ---------------------------------------------------------------------------- commands


def _device(volume_id: str) -> str:
    """Return the stable path of an attached volume."""
    return f"/dev/disk/by-id/virtio-{volume_id[:20]}"


def _forget_mount(mount: str) -> str:
    """Remove a mount point from ``/etc/fstab``."""
    return f"sudo sed -i '\\#^[^ ]* {mount} #d' /etc/fstab && sudo systemctl daemon-reload"


def mounted_command(config: Path, volume_id: str, mount: str) -> Command:
    """Succeed when a volume is the one mounted on ``mount``, on the db."""
    script = (
        f'test "$(findmnt -n -o SOURCE {shlex.quote(mount)})" = '
        f'"$(readlink -f {shlex.quote(_device(volume_id))})"'
    )
    return ssh_command(config, Role.DB, (script,), timeout_s=30.0)


def unmount_command(config: Path, mount: str) -> Command:
    """Unmount the data volume of the db, and forget it: a reboot must not expect it."""
    quoted = shlex.quote(mount)
    script = f"{{ ! mountpoint -q {quoted} || sudo umount {quoted}; }} && {_forget_mount(mount)}"
    return ssh_command(config, Role.DB, (script,), timeout_s=120.0)


def mount_command(config: Path, volume_id: str, mount: str) -> Command:
    """Mount a volume on the db, and record it in ``/etc/fstab``.

    The mount script of the machine formats a blank disk: one is refused here.
    """
    device = shlex.quote(_device(volume_id))
    script = (
        f"for _ in $(seq {DEVICE_WAIT_S}); do test -b {device} && break; sleep 1; done; "
        f'test -n "$(sudo blkid -o value -s TYPE {device})" || '
        f"{{ echo {device} is missing or blank >&2; exit 1; }}; "
        f"{_forget_mount(mount)} && "
        f"sudo {MOUNT_SCRIPT_PATH} {shlex.quote(volume_id)} {shlex.quote(mount)}"
    )
    return ssh_command(config, Role.DB, (script,), timeout_s=DEVICE_WAIT_S + 120.0)


# -------------------------------------------------------------------------------- stacks


def stack_specs(
    session: infra.InfraSession, data: DataVolume, restored_id: str
) -> tuple[infra.StackSpec, infra.StackSpec]:
    """Build the ``storage`` and ``servers`` stacks using a restored volume (reads the cloud)."""
    deployment = session.deployment
    env = deployment.infra.env
    others = [v for v in data_volumes(deployment.infra) if v.role != data.role]
    storage = infra.get_stack(session, naming.stack_name(env, Stack.STORAGE))
    found = {v.name: [i.id for i in infra.find_volumes(session, v.name)] for v in others}
    adoptions = [
        *resolve_adoptions(
            others,
            found,
            storage.parameters if storage else None,
            storage.outputs if storage else None,
        ),
        Adoption(data, restored_id),
    ]
    upstream = {**infra.upstream_outputs(session), data.output: restored_id}
    access = AccessState()  # only used by the net stack
    return (
        infra.build_stack_spec(Stack.STORAGE, deployment, access, adoptions),
        infra.build_stack_spec(Stack.SERVERS, deployment, access, upstream=upstream),
    )


def allowed_changes(spec: infra.StackSpec, data: DataVolume) -> tuple[set[str], set[str]]:
    """Return what a restore may replace in a stack, and what may change at all (pure).

    ``storage`` forgets its volume (kept: ``Retain``) and ``servers`` swaps the attachment. The
    VM only sees another ``user_data``, which never rebuilds it: replacing it is refused.
    """
    if spec.stack == Stack.STORAGE:
        return {data.resource}, {data.resource}
    attachment = attachment_resource(data.role)
    return {attachment}, {attachment, server_resource(data.role)}


def preview(session: infra.InfraSession, data: DataVolume, restored_id: str) -> None:
    """Refuse a restore that would change anything else in the stacks (reads the cloud).

    Raises
    ------
    InfraError
        A stack has other changes, or Heat would replace the VM.
    """
    for spec in stack_specs(session, data, restored_id):
        replace, only = allowed_changes(spec, data)
        infra.check(infra.plan(session, spec), allow_replace=replace, only=only)


def update_stacks(session: infra.InfraSession, data: DataVolume, restored_id: str) -> None:
    """Put the restored volume in both stacks (I/O).

    Raises
    ------
    InfraError
        Heat refused or failed.
    RestoreError
        The storage stack still names another volume.
    """
    for spec in stack_specs(session, data, restored_id):
        replace, only = allowed_changes(spec, data)
        final = infra.apply(session, spec, allow_replace=replace, only=only, assume_yes=True)
        if spec.stack == Stack.STORAGE:
            given = final.outputs.get(data.output) if final else None
            if given != restored_id:
                raise RestoreError(f"{spec.name} gives {given} instead of {restored_id}")


# ----------------------------------------------------------------------------------- I/O


@dataclass(frozen=True)
class Restore:
    """What the steps of a restore need.

    Attributes
    ----------
    session : infra.InfraSession
        Cloud access.
    context : deploy.DeployContext
        Access to the machines.
    data : DataVolume
        The database volume of ``infra.yaml``.
    mount : str
        Where it is mounted.
    snapshot : SnapshotInfo
        What to restore.
    now : datetime
        Date given to the replaced volume.
    sleep : Callable[[float], None]
        Waits (seconds).
    """

    session: infra.InfraSession
    context: deploy.DeployContext
    data: DataVolume
    mount: str
    snapshot: SnapshotInfo
    now: datetime
    sleep: Callable[[float], None]

    @property
    def runner(self) -> Runner:
        """Runs the commands."""
        return self.session.runner

    @property
    def config(self) -> Path:
        """Generated ``ssh_config``."""
        return self.context.ssh_config

    def detail(self, volume_id: str) -> VolumeDetail:
        """Read a volume (I/O)."""
        command = volume.show_command(self.session.cli, volume_id)
        found = volume.parse_volume_show(parse_json(self.runner.run(command)))
        if found is None:
            raise RestoreError(f"cannot read the volume {volume_id}")
        return found

    def named(self, name: str) -> VolumeDetail | None:
        """Read the only volume with a name (I/O)."""
        found = infra.find_volumes(self.session, name)
        if len(found) > 1:
            ids = ", ".join(info.id for info in found)
            raise RestoreError(f"{len(found)} volumes are called {name} ({ids})")
        return self.detail(found[0].id) if found else None


def progress(restore: Restore) -> Progress:
    """Find out where the restore stands (I/O, read-only).

    Raises
    ------
    RestoreError
        See :func:`next_stage`; or a stack is missing or unhealthy.
    """
    name = naming.stack_name(restore.session.deployment.infra.env, Stack.SERVERS)
    servers = infra.get_stack(restore.session, name)
    if servers is None or not servers.parameters.get(restore.data.output):
        raise RestoreError(f"{name} does not tell which volume is in use")
    in_use = restore.detail(servers.parameters[restore.data.output])
    mounted = restore.runner.run(
        mounted_command(restore.config, in_use.id, restore.mount), check=False
    )
    return next_stage(
        restore.snapshot.id,
        in_use,
        restore.named(restore.data.name),
        restore.named(volume.restoring_name(restore.data)),
        mounted=mounted.ok,
    )


def create_volume(restore: Restore) -> VolumeDetail:
    """Create the volume from the snapshot, under its temporary name (I/O)."""
    command = volume.create_command(
        restore.session.cli,
        restore.snapshot.id,
        volume.restoring_name(restore.data),
        restore.session.deployment.infra.volume_type,
        f"restored by ff-ops from {restore.snapshot.name}",
    )
    created = volume.parse_volume_show(parse_json(restore.runner.run(command)))
    if created is None:
        raise RestoreError("openstack gave no ID for the volume")
    return created


def wait_available(restore: Restore, volume_id: str) -> None:
    """Wait until a volume is available (I/O).

    Raises
    ------
    RestoreError
        It is in error, or not available within :data:`VOLUME_ATTEMPTS`.
    """
    status = ""
    for _ in range(VOLUME_ATTEMPTS):
        status = restore.detail(volume_id).status
        if status == "available":
            return
        if status.startswith("error"):
            break
        restore.sleep(VOLUME_POLL_S)
    raise RestoreError(f"the volume {volume_id} is {status}")


def release_volume(restore: Restore, in_use: VolumeDetail) -> None:
    """Stop the services and unmount the volume in use (I/O).

    Raises
    ------
    RestoreError
        It failed, and everything was started again.
    """
    echo = restore.context.echo
    stops = (
        (Role.COMPUTE, ("stop", "stream")),
        (Role.EXPLORER, ("stop", "app")),
        (Role.DB, ("stop", "postgres")),
    )
    try:
        for role, arguments in stops:
            echo(f"  {role}: docker compose {' '.join(arguments)}")
            restore.runner.run(
                deploy.compose_command(
                    restore.config, role, *arguments, timeout_s=deploy.UP_TIMEOUT_S
                )
            )
        echo(f"  db: unmount {restore.mount}")
        restore.runner.run(unmount_command(restore.config, restore.mount))
    except BaseException as error:  # Ctrl-C too: nothing is swapped yet
        echo("  failed: start everything again on the same volume")
        commands = [mount_command(restore.config, in_use.id, restore.mount)]
        infra_config = restore.session.deployment.infra
        commands += [
            upgrade.start_command(restore.config, role, infra_config)
            for role in deploy.DEPLOYMENT_ORDER
        ]
        for command in commands:
            run_quietly(restore.runner, command)
        if isinstance(error, CommandError | ValueError):
            raise RestoreError(f"the volume was not released: {error}") from error
        raise


def swap_names(restore: Restore, in_use: VolumeDetail, restored: VolumeDetail) -> None:
    """Give the name of the data volume to the restored one (I/O)."""
    cli = restore.session.cli
    if in_use.name == restore.data.name:
        kept = volume.replaced_name(restore.data, restore.now)
        restore.context.echo(f"  rename {in_use.id} to {kept}")
        restore.runner.run(volume.rename_command(cli, in_use.id, kept))
    restore.context.echo(f"  rename {restored.id} to {restore.data.name}")
    restore.runner.run(volume.rename_command(cli, restored.id, restore.data.name))


def start_database(restore: Restore, restored_id: str) -> None:
    """Mount the restored volume and start Postgres (I/O).

    Raises
    ------
    CommandError
        The volume cannot be mounted, or Postgres not started.
    RestoreError
        Postgres does not answer.
    """
    restore.context.echo(f"  db: mount {restored_id} and start Postgres")
    restore.runner.run(mount_command(restore.config, restored_id, restore.mount))
    infra_config = restore.session.deployment.infra
    restore.runner.run(upgrade.start_command(restore.config, Role.DB, infra_config))
    findings = deploy.role_findings(restore.context, Role.DB)
    errors = [f.message for f in findings if f.level == Level.ERROR]
    if errors:
        raise RestoreError("; ".join(errors))


def suitable_version(
    runner: Runner, config: Path, candidates: Sequence[Deployed]
) -> Deployed | None:
    """Find the first deployment whose engine image runs on the database as it is (I/O).

    Versions that cannot read the schema (no ``fink-fat db status``) are passed over.
    """
    seen: set[str] = set()
    for candidate in candidates:
        tag = candidate.record.tag if candidate.record and candidate.complete else None
        if tag is None or tag in seen:
            continue
        seen.add(tag)
        result = runner.run(schema.schema_command(config, tag), check=False)
        state = schema.parse_schema(result.stdout) if result.ok else None
        if state is not None and not state.pending and not state.conflicts:
            return candidate
    return None
