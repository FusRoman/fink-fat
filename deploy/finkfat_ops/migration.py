"""Migration of the production database (part of ``ff-ops update``).

A migration cannot be undone: the previous image refuses a database that holds one it does
not know. It is therefore applied on its own, before the new version is deployed, behind a
restore point:

1. stop the stream, which flushes its SQL outbox;
2. stop Postgres cleanly (its UNLOGGED tables only survive a clean shutdown);
3. take a Cinder snapshot of the database volume, and wait until it is usable;
4. start Postgres;
5. ``fink-fat db migrate`` with the new image: all or nothing, in one transaction.

Any failure up to there starts the previous version again (:func:`migrate_database`). What
happens next belongs to the deployment of the new version.

Everything is pure except :func:`take_snapshot` and :func:`migrate_database`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from finkfat_ops import deploy, insertions, schema, upgrade, volume
from finkfat_ops.checks import Finding, Level
from finkfat_ops.naming import Role, premigrate_prefix
from finkfat_ops.openstack import OpenStackCli, parse_json
from finkfat_ops.runner import Command, CommandError, Runner, run_quietly
from finkfat_ops.ssh import ssh_command

MIGRATE_TIMEOUT_S = 3600.0
"""Longest migration."""

SNAPSHOT_POLL_S = 3.0
"""Time between two reads of the state of a snapshot."""

SNAPSHOT_ATTEMPTS = 200
"""Reads of the state of a snapshot before it is given up (10 minutes)."""


class MigrationError(ValueError):
    """The migration failed; the previous version was started again."""


# ------------------------------------------------------------------------ names, commands


def premigrate_name(env: str, tag: str, when: datetime) -> str:
    """Return a snapshot name, e.g. ``ffat-prod-premigrate-v1.2.0-20261201T093000Z``.

    :func:`finkfat_ops.volume.premigrate_target` reads the version back.
    """
    return f"{premigrate_prefix(env)}{tag}-{when:%Y%m%dT%H%M%SZ}"


def stop_stream_command(config: Path) -> Command:
    """Stop the stream, leaving it its grace period."""
    return deploy.compose_command(
        config, Role.COMPUTE, "stop", "stream", timeout_s=deploy.UP_TIMEOUT_S
    )


def stop_postgres_command(config: Path) -> Command:
    """Stop Postgres; fails unless it shut down cleanly (exit status 0, not killed)."""
    script = (
        f"{deploy.compose_script('stop', 'postgres')} && "
        "id=$(docker compose ps --all -q postgres) && "
        'test "$(docker inspect -f \'{{.State.ExitCode}}\' "$id")" = 0 && sync'
    )
    return ssh_command(config, Role.DB, (script,), timeout_s=deploy.UP_TIMEOUT_S)


def migrate_command(config: Path, tag: str) -> Command:
    """Run ``fink-fat db migrate`` with the engine image ``tag``, on the compute."""
    script = schema.engine_script("db", "migrate", tag=tag)
    return ssh_command(config, Role.COMPUTE, (script,), timeout_s=MIGRATE_TIMEOUT_S)


# -------------------------------------------------------------------------------- checks


def quota_findings(quotas: Sequence[volume.Quota], size_gb: int) -> list[Finding]:
    """Check that a snapshot of ``size_gb`` fits in the project's quotas (pure).

    The quotas are shared by everyone in the project. Cinder may count the size of a
    snapshot as disk space; an unknown quota is not an error, the snapshot itself decides.
    """
    needed = {"snapshots": 1, "gigabytes": size_gb}
    findings = [
        Finding(
            Level.ERROR,
            f"no room for a snapshot: {quota.resource} quota {quota.used}/{quota.limit}, "
            f"{needed[quota.resource]} needed",
            "ff-ops volume snapshots --prune, or ask for a larger quota",
        )
        for quota in quotas
        if quota.resource in needed and not quota.has_room(needed[quota.resource])
    ]
    if findings:
        return findings
    shown = next((q for q in quotas if q.resource == "snapshots"), None)
    used = f"{shown.used}/{shown.limit} snapshots used" if shown else "quota unknown"
    return [Finding(Level.OK, f"room for a snapshot ({used})")]


# ----------------------------------------------------------------------------------- I/O


@dataclass(frozen=True)
class RestorePoint:
    """The snapshot to take.

    Attributes
    ----------
    cli : OpenStackCli
        Command builder.
    volume_id : str
        Database volume.
    name : str
        Snapshot name.
    """

    cli: OpenStackCli
    volume_id: str
    name: str


def take_snapshot(
    runner: Runner,
    point: RestorePoint,
    inserted: Mapping[str, int],
    sleep: Callable[[float], None],
) -> str:
    """Take a snapshot, wait until it is usable, and return its ID (I/O).

    Parameters
    ----------
    runner : Runner
        Runs the commands.
    point : RestorePoint
        The snapshot.
    inserted : Mapping[str, int]
        Insertion counters recorded with it (see :mod:`finkfat_ops.insertions`).
    sleep : Callable[[float], None]
        Waits (seconds).

    Raises
    ------
    CommandError
        OpenStack refused it.
    MigrationError
        It did not become usable within :data:`SNAPSHOT_ATTEMPTS`.
    """
    command = volume.snapshot_command(
        point.cli,
        point.volume_id,
        point.name,
        "taken by ff-ops update before a migration",
        insertions.as_properties(inserted),
    )
    data = parse_json(runner.run(command)) or {}
    snapshot_id, status = str(data.get("id", "")), str(data.get("status", ""))
    if not snapshot_id:
        raise MigrationError(f"openstack gave no ID for the snapshot {point.name}")
    for _ in range(SNAPSHOT_ATTEMPTS):
        if status == "available":
            return snapshot_id
        if status.startswith("error"):
            break
        sleep(SNAPSHOT_POLL_S)
        show = volume.snapshot_show_command(point.cli, snapshot_id, json_output=True)
        status = str((parse_json(runner.run(show)) or {}).get("status", ""))
    raise MigrationError(f"the snapshot {point.name} ({snapshot_id}) is {status or 'unreadable'}")


def migrate_database(
    context: deploy.DeployContext,
    tag: str,
    point: RestorePoint,
    sleep: Callable[[float], None],
) -> None:
    """Bring the database to the schema of the engine image ``tag`` (I/O).

    The stream is left stopped on success: the caller deploys the new version.

    Raises
    ------
    MigrationError
        It failed, and the previous version was started again. That version refuses to run in
        the only case where the schema may have changed: a migration whose result is unknown.
    """
    runner, config, infra = context.runner, context.ssh_config, context.deployment.infra
    try:
        context.echo("  stop the stream")
        runner.run(stop_stream_command(config))
        # Nothing but the explorer writes any more; db restore compares with these.
        inserted = insertions.read(runner, config) or {}
        if not inserted:
            context.echo("  (insertion counters not readable: db restore will not know them)")
        context.echo("  stop Postgres")
        runner.run(stop_postgres_command(config))
        context.echo(f"  snapshot {point.name}")
        snapshot_id = take_snapshot(runner, point, inserted, sleep)
        context.echo(f"  snapshot {snapshot_id} available; start Postgres")
        runner.run(upgrade.start_command(config, Role.DB, infra))
        _require_healthy(context, Role.DB)
        context.echo("  fink-fat db migrate")
        _migrate(context, tag)
    except BaseException as error:  # Ctrl-C too: the services must not stay stopped
        context.echo("  failed: start the previous version again")
        for role in (Role.DB, Role.COMPUTE):  # no effect on what still runs
            run_quietly(runner, upgrade.start_command(config, role, infra))
        if isinstance(error, CommandError | ValueError):
            raise MigrationError(f"migration failed: {error}") from error
        raise


def _migrate(context: deploy.DeployContext, tag: str) -> None:
    """Apply the migrations, then read the schema: it alone tells whether they are (I/O).

    A lost connection says nothing about a migration that was already running.
    """
    runner, config = context.runner, context.ssh_config
    detail = ""
    try:
        result = runner.run(migrate_command(config, tag), check=False)
        for line in result.stdout.splitlines():
            context.echo(f"    {line}")
        detail = "" if result.ok else (result.stderr or result.stdout).strip()
    except CommandError as error:
        detail = str(error)
    read = runner.run(schema.schema_command(config, tag), check=False)
    state = schema.parse_schema(read.stdout) if read.ok else None
    if state is None:
        raise MigrationError(f"cannot read the schema after the migration; {detail or read.stderr}")
    if state.pending or state.conflicts:
        raise MigrationError(detail or f"{state.describe()} after the migration")
    context.echo(f"    {state.describe()}")


def _require_healthy(context: deploy.DeployContext, role: Role) -> None:
    """Run the health checks of a role, and stop if one fails (I/O)."""
    errors = [f.message for f in deploy.role_findings(context, role) if f.level == Level.ERROR]
    if errors:
        raise MigrationError(f"{role}: {'; '.join(errors)}")
