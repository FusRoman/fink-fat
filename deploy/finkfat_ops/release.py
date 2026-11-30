"""Updates and rollbacks of the services (``ff-ops update``, ``ff-ops rollback``).

An update is a deployment that is planned, checked and undone if it fails:

1. *plan* — what runs on each machine is compared with the target tag and the files of
   ``deploy/`` (:func:`plan_role`); machines with nothing to change are left alone;
2. *checks*, before any machine is touched — the images exist (they are pulled in advance),
   the configuration suits the target image, and the database schema does too
   (:func:`schema_findings`);
3. *apply* — db, compute, explorer; a machine that fails its health checks goes back to the
   image **and** the files it had (:func:`apply_role`), and the update stops there.

A rollback goes back to the deployment before the last change, read in the machines' own
history (:func:`rollback_target`). Image and files always move together: a configuration is
only valid for the version it was written for.

Everything is pure except :func:`apply_role`.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from finkfat_ops import deploy, fink_config, images
from finkfat_ops.checks import Finding, Level
from finkfat_ops.fink_config import Deployed
from finkfat_ops.naming import Role
from finkfat_ops.runner import Command, CommandError, CommandResult
from finkfat_ops.ssh import ssh_command

ROLE_IMAGES = {Role.COMPUTE: images.ImageTarget.ENGINE, Role.EXPLORER: images.ImageTarget.EXPLORER}
"""fink-fat image of each machine; the db only runs the image pinned in its compose file."""

SCHEMA_TIMEOUT_S = 300.0
"""Longest read of the schema status."""

FAILURE_LOG_LINES = 40
"""Log lines shown when a machine fails its health checks."""


# -------------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class RolePlan:
    """What a deployment would change on a machine.

    Attributes
    ----------
    role : Role
        The machine.
    before : Deployed
        What it has.
    tag : str
        Image tag to run.
    files : dict[str, bytes]
        Every file to send.
    """

    role: Role
    before: Deployed
    tag: str
    files: dict[str, bytes]

    @property
    def changes_tag(self) -> bool:
        """Whether another fink-fat image will run."""
        return self.role in ROLE_IMAGES and self.before.tag != self.tag

    @property
    def checks_image(self) -> bool:
        """Whether the target image has to be checked: it may never have run here.

        After a deployment that failed midway, the tag in place proves nothing.
        """
        return self.changes_tag or (self.role in ROLE_IMAGES and not self.before.complete)

    @property
    def changed_files(self) -> list[str]:
        """Bundle paths whose content changes."""
        names = self.before.files.keys() | self.files.keys()
        return sorted(n for n in names if self.before.files.get(n) != self.files.get(n))

    @property
    def needed(self) -> bool:
        """Whether anything changes, or the last deployment has to be completed."""
        return self.changes_tag or bool(self.changed_files) or not self.before.complete

    def describe(self) -> str:
        """Summarise the plan on one line."""
        if not self.needed:
            return f"{self.role}: up to date"
        parts = []
        if self.changes_tag:
            parts.append(f"images {self.before.tag} → {self.tag}")
        if self.changed_files:
            parts.append(f"files: {', '.join(self.changed_files)}")
        return f"{self.role}: {'; '.join(parts) or 'last deployment to complete'}"


def plan_role(role: Role, before: Deployed, tag: str, files: Mapping[str, bytes]) -> RolePlan:
    """Plan the deployment of ``tag`` and ``files`` on a machine (pure)."""
    return RolePlan(role, before, tag, dict(files))


# ------------------------------------------------------------------------------ checks


def prefetch_command(config: Path, registry: str, role: Role, tag: str) -> Command:
    """Pull the fink-fat image of a machine in advance (pure).

    It proves that the tag is published, and shortens the interruption of the update.
    """
    image = f"{images.image_name(registry, ROLE_IMAGES[role])}:{tag}"
    script = f"docker pull --quiet {shlex.quote(image)}"
    return ssh_command(config, role, (script,), timeout_s=deploy.PULL_TIMEOUT_S)


def prefetch_finding(role: Role, tag: str, result: CommandResult) -> Finding:
    """Turn the result of :func:`prefetch_command` into a finding (pure)."""
    if result.ok:
        return Finding(Level.OK, f"{role}: image {tag} available")
    detail = (result.stderr or result.stdout).strip().splitlines()
    return Finding(
        Level.ERROR,
        f"{role}: cannot pull the image {tag} ({detail[-1] if detail else 'no output'})",
        "ff-ops images list; the images are published once CI is green",
    )


def schema_command(config: Path, tag: str) -> Command:
    """Compare the database schema with the migrations of the engine image ``tag`` (pure).

    ``fink-fat db status`` in a throwaway container of the compute's compose project, which
    holds the database URL. Read-only; the running stream is not touched.
    """
    # The variable of the shell wins over the one of .env: same project, other image.
    script = (
        f"cd {deploy.REMOTE_DIR} && FFAT_TAG={shlex.quote(tag)} docker compose run --rm -T "
        "--no-deps stream db status --json < /dev/null"
    )
    return ssh_command(config, Role.COMPUTE, (script,), timeout_s=SCHEMA_TIMEOUT_S)


def schema_findings(tag: str, result: CommandResult) -> list[Finding]:
    """Decide whether the engine image ``tag`` may run on the database (pure).

    Returns
    -------
    list[Finding]
        ERROR when the schema cannot be read, is ahead of the image (it would refuse to
        start), or has migrations to receive (they cannot be undone by a rollback).
    """
    if fink_config.UNKNOWN_SUBCOMMAND in result.stderr:
        return [
            Finding(
                Level.WARN,
                f"fink-fat {tag} has no `db status`: its migrations are not checked",
                "compare crates/fink-fat-sql/sql/migrations between the two versions",
            )
        ]
    status = _parse_schema(result.stdout) if result.ok else None
    if status is None:
        detail = (result.stderr or result.stdout).strip() or f"exit status {result.returncode}"
        return [Finding(Level.ERROR, f"cannot read the database schema:\n{detail}")]
    version, pending, conflicts = status
    if conflicts:
        return [
            Finding(
                Level.ERROR,
                f"fink-fat {tag} cannot run on this database: {'; '.join(conflicts)}",
                "run a version that knows these migrations, or restore the database",
            )
        ]
    if pending:
        return [
            Finding(
                Level.ERROR,
                f"fink-fat {tag} migrates the database ({', '.join(pending)}), "
                "which no rollback undoes",
                "follow the Migrations procedure of DEPLOYMENT.md (snapshot, then deploy)",
            )
        ]
    return [Finding(Level.OK, f"database schema {version}, no migration pending")]


def _parse_schema(text: str) -> tuple[str, list[str], list[str]] | None:
    """Read ``fink-fat db status --json``: version, pending and conflicting migrations."""
    try:
        data = json.loads(text)
        version = "empty" if data["version"] is None else f"V{data['version']}"
        return version, list(map(str, data["pending"])), list(map(str, data["conflicts"]))
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------------------- rollback


@dataclass(frozen=True)
class RollbackTarget:
    """The deployment a machine would go back to.

    Attributes
    ----------
    plan : RolePlan
        The return to that deployment.
    name : str
        Its history entry.
    since : str
        Date of the ff-ops command that brought the current state.
    """

    plan: RolePlan
    name: str
    since: str


def _state(role: Role, deployed: Deployed) -> tuple[str | None, dict[str, bytes]]:
    """Return what makes two deployments of a role the same (the db has no fink-fat image)."""
    return (deployed.tag if role in ROLE_IMAGES else None, deployed.files)


def _operation(deployed: Deployed) -> str:
    """Date of the command that sent a deployment (its own date for an older ff-ops)."""
    if not deployed.complete and deployed.attempt and deployed.attempt.operation:
        return deployed.attempt.operation
    record = deployed.record
    return (record.operation or record.deployed_at) if record else ""


def rollback_target(
    role: Role, current: Deployed, history: Sequence[Deployed], name: str | None = None
) -> RollbackTarget | None:
    """Find the deployment before the last change of a machine (pure).

    Parameters
    ----------
    role : Role
        The machine.
    current : Deployed
        What it has.
    history : Sequence[Deployed]
        Its earlier deployments, newest first.
    name : str | None
        Entry asked for; ``None`` for the newest one that differs from ``current``.

    Returns
    -------
    RollbackTarget | None
        ``None`` when no earlier deployment differs.

    Raises
    ------
    ValueError
        No entry is called ``name``.
    """
    since, target = current, None
    for entry in history:
        if entry.record is None:
            continue
        if _state(role, entry) != _state(role, current):
            target = entry
            break
        # The same thing, redeployed: the change is older than this entry.
        since = entry
    if name is not None:
        target = fink_config.find_entry([e for e in history if e.record is not None], name)
    if target is None or target.record is None:
        return None
    plan = plan_role(role, current, target.record.tag, target.files)
    return RollbackTarget(plan, target.name, _operation(since))


def last_change(targets: Sequence[RollbackTarget]) -> list[RollbackTarget]:
    """Keep the machines changed by the most recent ff-ops command (pure).

    A command that only changed the compute must not take the explorer back to whatever it
    ran before an older change.
    """
    latest = max((target.since for target in targets), default="")
    return [target for target in targets if target.since == latest]


# --------------------------------------------------------------------------------- I/O


@dataclass(frozen=True)
class Outcome:
    """Result of :func:`apply_role`.

    Attributes
    ----------
    findings : list[Finding]
        Checks of the new deployment.
    logs : str
        End of the containers' logs, when it failed.
    restored : str | None
        Tag the machine was taken back to, when it was.
    restored_findings : list[Finding]
        Checks after that.
    """

    findings: list[Finding]
    logs: str = ""
    restored: str | None = None
    restored_findings: list[Finding] | None = None

    @property
    def ok(self) -> bool:
        """Whether the new deployment runs."""
        return _healthy(self.findings)


def _healthy(findings: Sequence[Finding]) -> bool:
    """No finding in error."""
    return all(finding.level != Level.ERROR for finding in findings)


def previous_deployment(before: Deployed, history: Sequence[Deployed]) -> Deployed | None:
    """Choose what to restore if the new deployment fails (pure).

    What the machine had, unless that had itself failed: then the last successful one.
    """
    if before.complete:
        return before
    return next((entry for entry in history if entry.record is not None), None)


def _deploy(
    context: deploy.DeployContext, role: Role, tag: str, files: Mapping[str, bytes]
) -> list[Finding]:
    """Deploy a role; a step that fails becomes a finding, so that it can be undone."""
    try:
        return deploy.deploy_role(replace(context, tag=tag), role, files)
    except CommandError as error:
        return [Finding(Level.ERROR, str(error).splitlines()[0], f"ff-ops logs {role}")]


def apply_role(context: deploy.DeployContext, plan: RolePlan, previous: Deployed | None) -> Outcome:
    """Deploy a planned role and, if it is unhealthy, restore ``previous`` (I/O).

    Parameters
    ----------
    context : deploy.DeployContext
        Configuration and runner.
    plan : RolePlan
        What to deploy.
    previous : Deployed | None
        What to restore on failure; ``None`` to leave the failed deployment in place.
    """
    findings = _deploy(context, plan.role, plan.tag, plan.files)
    if _healthy(findings):
        return Outcome(findings)
    # Read before the containers that failed are replaced.
    command = deploy.compose_command(
        context.ssh_config, plan.role, "logs", "--no-color", "--tail", str(FAILURE_LOG_LINES)
    )
    try:
        shown = context.runner.run(command, check=False).stdout
    except CommandError as error:
        shown = str(error)
    if previous is None or previous.record is None:
        return Outcome(findings, shown)
    tag = previous.record.tag
    return Outcome(findings, shown, tag, _deploy(context, plan.role, tag, previous.files))
