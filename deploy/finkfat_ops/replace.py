"""Replacement of a VM by a new one (``ff-ops vm replace``): the recovery of a broken machine.

The data of a machine lives on its data volume, which belongs to the ``storage`` stack; its
VM, boot disk, port and volume attachment belong to the ``servers`` stack and can be
rebuilt at will. A replacement:

1. remembers the image tag the machine runs, which is lost with its boot disk, in
   ``.state/`` (:class:`Replacement`);
2. stops its services cleanly (:mod:`finkfat_ops.services`), unless the machine does not
   answer any more;
3. takes a snapshot of its data volume;
4. shuts the VM down through Nova, so that the volume is detached from a stopped machine;
5. updates the servers stack without the role: Heat deletes the VM, its boot disk, its port
   and the attachment (:func:`delete_vm`); the data volume is kept;
6. updates it with the role again: a new VM, with the same fixed IP and the same data
   volume, mounted at its first boot (:func:`create_vm`).

The caller then waits for the first boot, deploys the remembered version and starts the
services stopped with it. ``infra.yaml`` is never modified: the role is only left out of the
template sent to Heat.

A replacement that stopped is run again: once the old VM is deleted, the record in
``.state/`` says so, and the command resumes with the creation.

Lost with the boot disk: the deployment history kept on the machine (``ff-ops rollback``
starts again from the new deployment) and the Docker volumes (the compute downloads its
ephemeris again at its first start).

Everything is pure except the functions of the I/O section.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from finkfat_ops import infra, upgrade, vm, volume
from finkfat_ops.access import AccessState
from finkfat_ops.config import Deployment
from finkfat_ops.heat.servers import server_id_output
from finkfat_ops.naming import Role, Stack
from finkfat_ops.services import start_services, stop_services
from finkfat_ops.stack import StackInfo


class ReplaceError(ValueError):
    """The replacement cannot go on."""


# ---------------------------------------------------------------------------------- pure


def without_vm(deployment: Deployment, role: Role) -> Deployment:
    """Return the configuration with ``role`` disabled: its VM is left out of the template.

    Parameters
    ----------
    deployment : Deployment
        Validated configuration, untouched.
    role : Role
        The machine to leave out.
    """
    roles = deployment.infra.roles
    disabled = roles.of(role).model_copy(update={"enabled": False})
    new_infra = deployment.infra.model_copy(
        update={"roles": roles.model_copy(update={str(role): disabled})}
    )
    return dataclasses.replace(deployment, infra=new_infra)


@dataclass(frozen=True)
class ServersSpecs:
    """The servers stack with and without the VM of a role.

    Attributes
    ----------
    full : infra.StackSpec
        As ``infra.yaml`` describes it.
    without : infra.StackSpec
        Without the VM of the role, its boot disk, port and attachment.
    """

    full: infra.StackSpec
    without: infra.StackSpec

    @property
    def resources(self) -> frozenset[str]:
        """Logical resources of the role: those only the full template has."""
        return frozenset(self.full.template["resources"]) - frozenset(
            self.without.template["resources"]
        )

    @property
    def protected(self) -> frozenset[str]:
        """Resources of the role that the replacement guard protects (VM, attachment)."""
        return self.resources & self.full.protected


def servers_specs(deployment: Deployment, role: Role, upstream: Mapping[str, str]) -> ServersSpecs:
    """Build the servers stack with and without the VM of ``role``.

    Parameters
    ----------
    deployment : Deployment
        Validated configuration.
    role : Role
        The machine replaced.
    upstream : Mapping[str, str]
        Parameters taken from the net and storage outputs
        (:func:`finkfat_ops.infra.upstream_outputs`).

    Raises
    ------
    ReplaceError
        The role is disabled in ``infra.yaml``: there is no VM to replace.
    """
    if not deployment.infra.roles.of(role).enabled:
        raise ReplaceError(f"{role} is disabled in infra.yaml: there is no VM to replace")
    access = AccessState()  # only used by the net stack
    return ServersSpecs(
        infra.build_stack_spec(Stack.SERVERS, deployment, access, upstream=upstream),
        infra.build_stack_spec(
            Stack.SERVERS, without_vm(deployment, role), access, upstream=upstream
        ),
    )


def has_vm(stack: StackInfo | None, role: Role) -> bool:
    """Whether the servers stack currently has a VM for ``role``."""
    return bool(stack is not None and stack.outputs.get(server_id_output(role)))


@dataclass(frozen=True)
class Replacement:
    """What survives the old VM, kept in ``.state/replace-<role>.json`` until the end.

    Attributes
    ----------
    role : Role
        The machine replaced.
    tag : str
        Image tag it ran, deployed again on the new VM.
    deleted : bool
        Whether the old VM is already deleted.
    """

    role: Role
    tag: str
    deleted: bool = False

    def to_json(self) -> str:
        """Serialize it."""
        return json.dumps({"role": str(self.role), "tag": self.tag, "deleted": self.deleted})

    @classmethod
    def from_json(cls, text: str) -> Replacement:
        """Read it back.

        Raises
        ------
        ReplaceError
            The record is unreadable.
        """
        try:
            data = json.loads(text)
            return cls(Role(data["role"]), str(data["tag"]), bool(data["deleted"]))
        except (ValueError, KeyError, TypeError) as error:
            raise ReplaceError(f"unreadable replacement record: {error}") from error


def record_path(state_dir: Path, role: Role) -> Path:
    """Return where the replacement of ``role`` is recorded."""
    return state_dir / f"replace-{role}.json"


# ----------------------------------------------------------------------------------- I/O


def load_record(state_dir: Path, role: Role) -> Replacement | None:
    """Read the record of an unfinished replacement of ``role``; ``None`` without one."""
    path = record_path(state_dir, role)
    return Replacement.from_json(path.read_text(encoding="utf-8")) if path.exists() else None


def save_record(state_dir: Path, replacement: Replacement) -> None:
    """Record a replacement in progress."""
    state_dir.mkdir(parents=True, exist_ok=True)
    record_path(state_dir, replacement.role).write_text(replacement.to_json(), encoding="utf-8")


def forget_record(state_dir: Path, role: Role) -> None:
    """Remove the record of a finished replacement."""
    record_path(state_dir, role).unlink(missing_ok=True)


@dataclass(frozen=True)
class Retirement:
    """How the old VM is taken out of service.

    Attributes
    ----------
    role : Role
        The machine replaced.
    ssh_config : Path
        Generated ``ssh_config``.
    stop : bool
        Stop its services cleanly first; ``False`` when the machine does not answer.
    snapshot : tuple[str, str] | None
        Volume ID and name of the snapshot to take; ``None`` for none.
    """

    role: Role
    ssh_config: Path
    stop: bool
    snapshot: tuple[str, str] | None


def retire_vm(
    session: infra.InfraSession,
    specs: ServersSpecs,
    retirement: Retirement,
    *,
    echo: Callable[[str], None],
    sleep: Callable[[float], None],
) -> None:
    """Stop the services, take the snapshot, shut the VM down, then delete it (I/O).

    Until the deletion starts, any failure starts the VM and its services again.

    Raises
    ------
    CommandError
        A service did not stop cleanly, or the snapshot was refused.
    SnapshotError
        The snapshot did not become usable.
    InfraError
        Heat refused or failed to delete the VM.
    """
    runner, role = session.runner, retirement.role
    env, cli = session.deployment.infra.env, session.cli
    config = retirement.ssh_config
    boot_id = ""
    powered_off = False
    try:
        if retirement.stop:
            boot_id = runner.run(upgrade.boot_id_command(config, role)).stdout.strip()
            stop_services(runner, config, role, echo=echo)
        if retirement.snapshot is not None:
            volume_id, name = retirement.snapshot
            echo(f"  snapshot {name}")
            command = volume.snapshot_command(cli, volume_id, name, "taken by ff-ops vm replace")
            volume.create_snapshot(runner, command, name, cli, sleep)
        # A stopped VM: Heat detaches the data volume from a machine that no longer writes.
        echo(f"  shut the {role} VM down")
        stop = runner.run(vm.power_command(cli, env, role, vm.Power.STOP), check=False)
        if stop.ok:
            powered_off = True
            upgrade.wait_server_status(runner, cli, env, role, "SHUTOFF", sleep=sleep)
        else:
            echo(f"  (Nova did not stop it: {stop.stderr.strip() or 'no reason given'})")
    except BaseException:  # Ctrl-C too: the services must not stay stopped
        echo("  failed: start everything again")
        if powered_off:
            runner.run(vm.power_command(cli, env, role, vm.Power.START), check=False)
            # Best effort: the original error is the one to report.
            with contextlib.suppress(ValueError):
                upgrade.wait_for_reboot(runner, config, role, boot_id, sleep)
        if retirement.stop:
            infra_config = session.deployment.infra
            start_services(runner, config, role, infra_config, echo=echo, check=False)
        raise
    echo(f"  delete the {role} VM (its data volume is kept)")
    delete_vm(session, specs)


def delete_vm(session: infra.InfraSession, specs: ServersSpecs) -> None:
    """Update the servers stack without the role's VM: Heat deletes it (I/O).

    Nothing but the role's resources may change, and only them may be deleted.

    Raises
    ------
    InfraError
        The stack has other pending changes, or Heat failed.
    """
    infra.apply(
        session,
        specs.without,
        allow_replace=specs.protected,
        only=specs.resources,
        assume_yes=True,
    )


def create_vm(session: infra.InfraSession, specs: ServersSpecs) -> StackInfo | None:
    """Update the servers stack with the role's VM again: Heat creates it (I/O).

    Returns
    -------
    StackInfo | None
        The stack afterwards (``None`` in dry-run).

    Raises
    ------
    InfraError
        The stack has other pending changes, or Heat failed.
    """
    return infra.apply(session, specs.full, only=specs.resources, assume_yes=True)
