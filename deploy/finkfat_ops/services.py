"""Clean stop and start of the services of a machine, around an operation on its VM.

The stream of the compute writes to the database: it stops before Postgres and starts after
it, as for a migration (:func:`stopped_first`). Postgres exits cleanly, after a checkpoint,
so its next start needs no crash recovery; the stream flushes its SQL outbox within its
grace period. The containers are ``restart: unless-stopped``: stopped this way, they stay
stopped across a reboot until :func:`start_services`.

Everything is pure except :func:`stop_services` and :func:`start_services`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from finkfat_ops import migration, upgrade
from finkfat_ops.config import InfraConfig
from finkfat_ops.deploy import UP_TIMEOUT_S, compose_command
from finkfat_ops.naming import Role
from finkfat_ops.runner import Runner


def stopped_first(role: Role) -> tuple[Role, ...]:
    """Machines whose services must stop before those of ``role``, and start after (pure).

    The stream writes to the database: it stops before Postgres, as for a migration.
    """
    return (Role.COMPUTE,) if role == Role.DB else ()


def stop_services(runner: Runner, config: Path, role: Role, *, echo: Callable[[str], None]) -> None:
    """Stop the services of ``role`` cleanly, and first those that depend on it (I/O).

    Raises
    ------
    CommandError
        A service did not stop, or Postgres did not exit cleanly.
    """
    if Role.COMPUTE in stopped_first(role):
        echo("  stop the stream (compute)")
        runner.run(migration.stop_stream_command(config))
    if role == Role.DB:
        echo("  stop Postgres, cleanly")
        runner.run(migration.stop_postgres_command(config))
    echo(f"  docker compose stop ({role})")
    runner.run(compose_command(config, role, "stop", timeout_s=UP_TIMEOUT_S))


def start_services(  # noqa: PLR0913 (I/O dependencies, keyword-only)
    runner: Runner,
    config: Path,
    role: Role,
    infra: InfraConfig,
    *,
    echo: Callable[[str], None],
    check: bool = True,
) -> None:
    """Start the services of ``role``, then those stopped with them (I/O).

    Parameters
    ----------
    runner : Runner
        Runs the commands.
    config : Path
        Generated ``ssh_config``.
    role : Role
        The machine.
    infra : InfraConfig
        Versioned structure (where the data volume is mounted).
    echo : Callable[[str], None]
        Prints a step.
    check : bool
        Raise on the first failure; ``False`` tries every machine (after a failure).

    Raises
    ------
    CommandError
        A machine did not start its services (only when ``check``).
    """
    for machine in (role, *stopped_first(role)):
        echo(f"  docker compose up -d ({machine})")
        runner.run(upgrade.start_command(config, machine, infra), check=check)
