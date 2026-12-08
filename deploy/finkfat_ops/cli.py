"""Command-line interface of ff-ops (wiring only: no logic lives here)."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from finkfat_ops import access as access_ops
from finkfat_ops import deploy as deploy_ops
from finkfat_ops import doctor as doctor_ops
from finkfat_ops import extend as extend_ops
from finkfat_ops import fink_config as fink_config_ops
from finkfat_ops import images as images_ops
from finkfat_ops import infra as infra_ops
from finkfat_ops import insertions as insertions_ops
from finkfat_ops import migration as migration_ops
from finkfat_ops import naming
from finkfat_ops import release as release_ops
from finkfat_ops import replace as replace_ops
from finkfat_ops import restore as restore_ops
from finkfat_ops import schema as schema_ops
from finkfat_ops import services as services_ops
from finkfat_ops import ssh as ssh_ops
from finkfat_ops import status as status_ops
from finkfat_ops import upgrade as upgrade_ops
from finkfat_ops import vm as vm_ops
from finkfat_ops import volume as volume_ops
from finkfat_ops.checks import Finding, Level, check_sensitive_files
from finkfat_ops.config import ConfigError, Deployment, DeployPaths, load_deployment
from finkfat_ops.heat.net import ADMIN_SSH_RESOURCE
from finkfat_ops.heat.storage import data_volumes
from finkfat_ops.naming import Role, Stack
from finkfat_ops.openstack import (
    OpenStackCli,
    ProjectMismatchError,
    default_openstack_binary,
    parse_json,
    profile_password,
    verify_project,
)
from finkfat_ops.runner import (
    CommandError,
    CommandResult,
    DryRunRunner,
    Runner,
    SubprocessRunner,
)
from finkfat_ops.stack import StackInfo

DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parents[1]
"""The ``deploy/`` directory this package lives in."""

console = Console(soft_wrap=True)
error_console = Console(soft_wrap=True, stderr=True)
"""Remote commands' error output (``ff-ops ssh … -- <cmd>``)."""

app = typer.Typer(
    name="ff-ops",
    help="Manage the fink-fat production instance on OpenStack. See deploy/README.md.",
    no_args_is_help=True,
    add_completion=False,
)
config_app = typer.Typer(
    help="Deployment configuration: check. fink-fat's: edit, diff, push, history, rollback.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")
infra_app = typer.Typer(
    help="Heat stacks: render, preview, apply, inspect and destroy.", no_args_is_help=True
)
app.add_typer(infra_app, name="infra")
access_app = typer.Typer(
    help="Source ranges allowed to SSH into the bastion.", no_args_is_help=True
)
app.add_typer(access_app, name="access")
volume_app = typer.Typer(help="Persistent data volumes and their snapshots.", no_args_is_help=True)
app.add_typer(volume_app, name="volume")
db_app = typer.Typer(help="The database: restore it from a snapshot.", no_args_is_help=True)
app.add_typer(db_app, name="db")
vm_app = typer.Typer(help="The VMs: list, console log, reboot, stop, start.", no_args_is_help=True)
app.add_typer(vm_app, name="vm")
images_app = typer.Typer(
    help="Docker images on GHCR: published tags, troubleshooting builds.", no_args_is_help=True
)
app.add_typer(images_app, name="images")


class TunnelTarget(StrEnum):
    """Private web UIs reachable through ``ff-ops tunnel``."""

    PGADMIN = "pgadmin"
    ADMIN = "admin"

    @property
    def remote_port(self) -> int:
        """Port of the UI on the explorer's loopback."""
        if self is TunnelTarget.ADMIN:
            return ssh_ops.ADMIN_EXPLORER_PORT
        return ssh_ops.PGADMIN_PORT


@dataclass
class AppContext:
    """State shared by every command.

    Attributes
    ----------
    paths : DeployPaths
        Deployment file locations.
    runner : Runner
        Executes external commands (real, dry-run or fake).
    dry_run : bool
        Commands are printed, not run; nothing local is written either.
    openstack_binary : str
        The ``openstack`` executable.
    confirm : Callable[[str], bool]
        Asks the operator a yes/no question.
    prompt : Callable[[str], str]
        Asks the operator to type a value.
    ask_secret : Callable[[str], str]
        Asks the operator to type a secret, without echoing it.
    sleep : Callable[[float], None]
        Waits (seconds).
    """

    paths: DeployPaths
    runner: Runner
    dry_run: bool = False
    openstack_binary: str = field(default_factory=default_openstack_binary)
    confirm: Callable[[str], bool] = lambda question: typer.confirm(question, default=False)
    prompt: Callable[[str], str] = lambda question: typer.prompt(question, default="")
    ask_secret: Callable[[str], str] = lambda question: typer.prompt(question, hide_input=True)
    sleep: Callable[[float], None] = time.sleep


@app.callback()
def main_callback(
    ctx: typer.Context,
    deploy_dir: Annotated[
        Path, typer.Option(help="The deploy/ directory holding infra.yaml and secrets.env.")
    ] = DEFAULT_DEPLOY_DIR,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print external commands instead of running them.")
    ] = False,
) -> None:
    """Build the shared context, unless a test already injected one."""
    if ctx.obj is None:
        runner: Runner = DryRunRunner(echo=_print_plain) if dry_run else SubprocessRunner()
        ctx.obj = AppContext(
            paths=DeployPaths(deploy_dir.resolve()), runner=runner, dry_run=dry_run
        )


def _print_plain(line: str) -> None:
    """Print a line verbatim (no rich markup: ``[dry-run]`` must stay visible)."""
    console.print(line, markup=False, highlight=False)


_LEVEL_STYLE = {Level.OK: "[green]✔[/]", Level.WARN: "[yellow]⚠[/]", Level.ERROR: "[red]✘[/]"}


def _print_findings(findings: list[Finding]) -> None:
    """Print findings, each followed by its fix when there is one."""
    for finding in findings:
        console.print(f"{_LEVEL_STYLE[finding.level]} {escape(finding.message)}")
        if finding.fix and finding.level != Level.OK:
            console.print(f"    → {escape(finding.fix)}", style="dim")


def _deployment_table(deployment: Deployment) -> Table:
    """Summarise the validated deployment as a table (no secret is shown)."""
    infra, local = deployment.infra, deployment.local
    table = Table(
        title=f"fink-fat {infra.env} — project {local.openstack.project} ({local.openstack.cloud})"
    )
    for column in ("role", "enabled", "flavor", "fixed IP", "data volume", "public"):
        table.add_column(column)
    for role, cfg in infra.roles.items():
        volume = f"{cfg.volume.size_gb} GB → {cfg.volume.mount}" if cfg.volume else "—"
        table.add_row(
            str(role),
            "yes" if cfg.enabled else "no",
            cfg.flavor,
            str(cfg.fixed_ip),
            volume,
            "floating IP" if cfg.floating_ip else "—",
        )
    return table


@config_app.command("check")
def config_check(ctx: typer.Context) -> None:
    """Validate infra.yaml, infra.local.yaml and secrets.env without contacting anything.

    Also checks that the gitignored files are not tracked by git and are private (600).

    Example: ff-ops config check
    """
    app_ctx: AppContext = ctx.obj
    failed = False
    try:
        deployment = load_deployment(app_ctx.paths)
    except ConfigError as error:
        failed = True
        for problem in error.problems:
            console.print(f"[red]✘[/] {problem}")
    else:
        console.print(_deployment_table(deployment))
        local = deployment.local
        console.print(f"SSH allowed from: {', '.join(str(c) for c in local.admin_cidrs)}")
        console.print(f"explorer domain: {local.explorer_domain or '(none — plain HTTP)'}")
        console.print("[green]✔[/] configuration is valid")
    findings = check_sensitive_files(app_ctx.paths, app_ctx.runner)
    if not failed:
        # compose/ and config/ files of the enabled roles, stream.yaml included.
        enabled = deploy_ops.ordered_roles(deployment.infra, None)
        findings += deploy_ops.file_findings(enabled, app_ctx.paths)
    _print_findings(findings)
    if failed or _any_error(findings):
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------------- helpers


@contextmanager
def _fail_nicely() -> Generator[None]:
    """Turn the expected errors into a red message and exit status 1."""
    try:
        yield
    except ConfigError as error:
        for problem in error.problems:
            console.print(f"[red]✘[/] {problem}")
        raise typer.Exit(code=1) from error
    except (
        infra_ops.InfraError,
        CommandError,
        ProjectMismatchError,
        ValueError,
    ) as error:
        console.print(f"[red]✘[/] {error}")
        raise typer.Exit(code=1) from error


def _session(app_ctx: AppContext, *, verify: bool = True) -> infra_ops.InfraSession:
    """Load the configuration and, unless ``verify`` is false, check the cloud project.

    The password of a password-based profile is asked here, once, only when the cloud is
    really contacted (not for ``verify=False`` nor in dry-run mode).
    """
    deployment = load_deployment(app_ctx.paths)
    target = deployment.local.openstack
    contacts_cloud = verify and not app_ctx.dry_run
    password = profile_password(
        target.ask_password and contacts_cloud, os.environ, app_ctx.ask_secret
    )
    cli = OpenStackCli(cloud=target.cloud, binary=app_ctx.openstack_binary, password=password)
    if verify:
        project_id = verify_project(cli, app_ctx.runner, target.project)
        if project_id:
            label = (
                project_id if target.project == project_id else f"{target.project} ({project_id})"
            )
            console.print(f"[green]✔[/] project {label}")
    return infra_ops.InfraSession(
        deployment=deployment,
        paths=app_ctx.paths,
        cli=cli,
        runner=app_ctx.runner,
        echo=console.print,
        confirm=app_ctx.confirm,
    )


def _access_state(app_ctx: AppContext) -> access_ops.AccessState:
    """Read ``.state/access.yaml``."""
    return access_ops.load_access_state(access_ops.access_state_path(app_ctx.paths.state_dir))


def _spec(
    session: infra_ops.InfraSession, app_ctx: AppContext, stack: Stack
) -> infra_ops.StackSpec:
    """Build the specification of ``stack`` from the configuration alone (no cloud call)."""
    return infra_ops.build_stack_spec(stack, session.deployment, _access_state(app_ctx))


def _resolved_spec(
    session: infra_ops.InfraSession, app_ctx: AppContext, stack: Stack
) -> infra_ops.StackSpec:
    """Build the specification of ``stack``, with the decisions that need the cloud."""
    return infra_ops.resolve_spec(session, stack, _access_state(app_ctx))


StackArgument = Annotated[Stack, typer.Argument(help="Which stack (net, storage, servers).")]
OptionalStackArgument = Annotated[
    Stack | None, typer.Argument(help="Which stack (net, storage, servers).")
]


# ------------------------------------------------------------------------------- infra


@infra_app.command("render")
def infra_render(ctx: typer.Context, stack: OptionalStackArgument = None) -> None:
    """Write the Heat template of a stack to deploy/.build/ (contacts nothing).

    The stack must be named: without it, this help is shown and nothing is written.

    Example: ff-ops infra render net
    """
    if stack is None:
        _print_help(ctx)
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx, verify=False)
        path = infra_ops.render(session, _spec(session, app_ctx, stack))
        console.print(f"[green]✔[/] {path}")
        console.print(f"    check it with: openstack orchestration template validate -t {path}")


@infra_app.command("plan")
def infra_plan(ctx: typer.Context, stack: OptionalStackArgument = None) -> None:
    """Preview what applying a stack would change, without changing anything.

    Without a stack, the three stacks are previewed in order (net, storage, servers);
    a stack that cannot be previewed is reported and the next one is still shown.

    Examples: ff-ops infra plan    ·    ff-ops infra plan servers
    """
    app_ctx: AppContext = ctx.obj
    failed = False
    with _fail_nicely():
        session = _session(app_ctx)
        for current in [stack] if stack is not None else list(Stack):
            try:
                _print_plan(session, app_ctx, current)
            except (infra_ops.InfraError, CommandError) as error:
                name = naming.stack_name(session.deployment.infra.env, current)
                console.print(f"{name}: [red]✘[/] {error}")
                failed = True
    if failed:
        raise typer.Exit(code=1)


def _print_help(ctx: typer.Context) -> NoReturn:
    """Print the help of the current command and stop (used when a stack is not named)."""
    console.print(ctx.get_help(), markup=False, highlight=False)
    raise typer.Exit(code=0)


def _print_plan(session: infra_ops.InfraSession, app_ctx: AppContext, stack: Stack) -> None:
    """Preview one stack and print its changes, adoptions and guard violations."""
    planned = infra_ops.plan(session, _resolved_spec(session, app_ctx, stack))
    state = "will be created" if planned.existing is None else planned.existing.status
    console.print(f"{planned.spec.name}: {state}")
    lines = [
        *infra_ops.describe_adoptions(planned.spec),
        *infra_ops.describe_changes(planned.changes, creating=planned.existing is None),
        *infra_ops.describe_ignored(planned),
    ]
    for line in lines:
        console.print(f"  {line}", markup=False)
    violations = infra_ops.stack_ops.guard_violations(planned.changes, planned.spec.protected)
    if violations:
        console.print(f"[red]✘[/] {infra_ops.describe_violations(planned.spec, violations)}")


@infra_app.command("apply")
def infra_apply(
    ctx: typer.Context,
    stack: OptionalStackArgument = None,
    allow_replace: Annotated[
        list[str] | None,
        typer.Option(help="Protected resource that may be replaced or deleted (repeatable)."),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Create or update a stack: preview, replacement guard, confirmation, then apply.

    The stack must be named: without it, this help is shown and nothing is applied.

    Example: ff-ops infra apply net
    """
    if stack is None:
        _print_help(ctx)
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        _apply_stack(app_ctx, _session(app_ctx), stack, allow_replace=allow_replace or [], yes=yes)


def _apply_stack(
    app_ctx: AppContext,
    session: infra_ops.InfraSession,
    stack: Stack,
    *,
    allow_replace: list[str],
    yes: bool,
) -> None:
    """Create or update one stack; the servers stack also writes the SSH configuration."""
    spec = _resolved_spec(session, app_ctx, stack)
    for name in allow_replace:
        if app_ctx.prompt(f"type '{name}' to confirm it may be destroyed") != name:
            raise infra_ops.InfraError("cancelled")
    before = infra_ops.get_stack(session, spec.name) if stack == Stack.SERVERS else None
    final = infra_ops.apply(session, spec, allow_replace=allow_replace, assume_yes=yes)
    if final is not None:
        console.print(f"[green]✔[/] {final.name}: {final.status}")
    if stack == Stack.SERVERS and final is not None:
        _report_ssh_access(infra_ops.write_ssh_access(session, before, final))


def _report_ssh_access(config: Path | None) -> None:
    """Tell where the SSH configuration was written and what to do next."""
    if config is None:
        return
    console.print(f"[green]✔[/] {config}")
    console.print(
        "    next: ff-ops init (waits for cloud-init, then checks each machine)", style="dim"
    )


@infra_app.command("show")
def infra_show(ctx: typer.Context) -> None:
    """Show the status and outputs of every stack.

    Example: ff-ops infra show
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        table = Table(title="Heat stacks")
        for column in ("stack", "status", "reason / outputs"):
            table.add_column(column)
        env = session.deployment.infra.env
        for stack in Stack:
            name = naming.stack_name(env, stack)
            info = infra_ops.get_stack(session, name)
            if info is None:
                table.add_row(name, "absent", "")
                continue
            detail = info.reason if not info.healthy else ", ".join(sorted(info.outputs))
            style = "green" if info.healthy else "red"
            table.add_row(name, f"[{style}]{info.status}[/]", detail)
        console.print(table)


@infra_app.command("destroy")
def infra_destroy(ctx: typer.Context, stack: StackArgument) -> None:
    """Delete a stack and every resource it owns (retyping its name is required).

    Data volumes (storage stack, deletion policy Retain) survive the deletion.

    Example: ff-ops infra destroy servers
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        spec = _spec(session, app_ctx, stack)
        if app_ctx.prompt(f"type '{spec.name}' to delete it") != spec.name:
            raise infra_ops.InfraError("cancelled")
        infra_ops.destroy(session, spec, assume_yes=True)
        console.print(f"[green]✔[/] {spec.name} deleted")
        if stack == Stack.STORAGE:
            console.print(
                "    the data volumes are kept (Retain): `ff-ops infra apply storage` adopts "
                "them again, `ff-ops volume list` shows them",
                style="dim",
            )


# ------------------------------------------------------------------------------ access


def _detect_public_ip(app_ctx: AppContext) -> IPv4Address:
    """Ask the public echo service for this machine's IPv4 address."""
    result = app_ctx.runner.run(access_ops.public_ip_command())
    return access_ops.parse_public_ip(result.stdout)


@access_app.command("list")
def access_list(ctx: typer.Context) -> None:
    """List the ranges allowed to SSH into the bastion and check the current IP.

    Example: ff-ops access list
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        deployment = load_deployment(app_ctx.paths)
        state = _access_state(app_ctx)
        table = Table(title="SSH into the bastion is allowed from")
        table.add_column("range")
        table.add_column("managed by")
        for cidr in deployment.local.admin_cidrs:
            table.add_row(str(cidr), "infra.local.yaml (stable)")
        for cidr in state.dynamic_cidrs:
            table.add_row(str(cidr), "ff-ops access (dynamic)")
        console.print(table)
        if app_ctx.dry_run:
            return
        ip = _detect_public_ip(app_ctx)
        cidrs = access_ops.effective_ssh_cidrs(deployment.local, state)
        if access_ops.covers(cidrs, ip):
            console.print(f"[green]✔[/] your current IP {ip} is allowed")
        else:
            console.print(f"[yellow]⚠[/] your current IP {ip} is not allowed")
            console.print("    → ff-ops access allow-me", style="dim")


def _apply_access(app_ctx: AppContext, new_state: access_ops.AccessState, yes: bool) -> None:
    """Apply the SSH rules of ``new_state`` to the net stack, then record the state."""
    session = _session(app_ctx)
    spec = infra_ops.build_stack_spec(Stack.NET, session.deployment, new_state)
    infra_ops.apply(session, spec, only={ADMIN_SSH_RESOURCE}, assume_yes=yes)
    if app_ctx.dry_run:
        _print_plain("[dry-run] .state/access.yaml left unchanged")
        return
    access_ops.save_access_state(access_ops.access_state_path(app_ctx.paths.state_dir), new_state)
    console.print("[green]✔[/] SSH rules updated")


@access_app.command("allow-me")
def access_allow_me(
    ctx: typer.Context,
    temporary: Annotated[
        bool, typer.Option(help="Add this IP without removing the previous dynamic ones.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Allow this machine's current public IP to SSH into the bastion.

    By default the new IP replaces the previous dynamic one (stable ranges of
    infra.local.yaml are never touched).

    Example: ff-ops access allow-me --temporary
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        ip = _detect_public_ip(app_ctx)
        console.print(f"current public IP: {ip}")
        new_state = access_ops.allow(_access_state(app_ctx), ip, temporary=temporary)
        _apply_access(app_ctx, new_state, yes)


@access_app.command("revoke")
def access_revoke(
    ctx: typer.Context,
    cidr: Annotated[str, typer.Argument(help="Dynamic range to remove, e.g. 198.51.100.7/32.")],
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Remove a dynamic range from the SSH rules of the bastion.

    Example: ff-ops access revoke 198.51.100.7/32
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        deployment = load_deployment(app_ctx.paths)
        new_state = access_ops.revoke(_access_state(app_ctx), deployment.local, IPv4Network(cidr))
        _apply_access(app_ctx, new_state, yes)


# ------------------------------------------------------------------------------ volume


@volume_app.command("list")
def volume_list(ctx: typer.Context) -> None:
    """List the data volumes: size, status, attachment and how the storage stack manages them.

    Example: ff-ops volume list
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        infra = session.deployment.infra
        existing = infra_ops.get_stack(session, naming.stack_name(infra.env, Stack.STORAGE))
        parameters = existing.parameters if existing else None
        outputs = existing.outputs if existing else None
        table = Table(title="Data volumes")
        for column in ("role", "volume", "size", "status", "attached to", "managed", "ID"):
            table.add_column(column)
        labels = []
        for volume in data_volumes(infra):
            found = infra_ops.find_volumes(session, volume.name)
            if not found:
                table.add_row(str(volume.role), volume.name, f"({volume.size_gb} GB)", "absent")
            for info in found:
                label = volume_ops.management(volume, info.id, parameters, outputs)
                labels.append(label)
                table.add_row(
                    str(volume.role),
                    volume.name,
                    f"{info.size_gb} GB",
                    info.status,
                    info.attached_to or "—",
                    label,
                    info.id,
                )
        console.print(table)
        if volume_ops.ORPHAN in labels:
            console.print(
                f"[yellow]⚠[/] '{volume_ops.ORPHAN}' volumes are managed by no stack: "
                "`ff-ops infra apply storage` adopts them"
            )


def _single_volume(
    app_ctx: AppContext, session: infra_ops.InfraSession, name: str
) -> volume_ops.VolumeInfo:
    """Find the only volume called ``name`` (a placeholder in dry-run mode)."""
    found = infra_ops.find_volumes(session, name)
    if app_ctx.dry_run and not found:
        return volume_ops.VolumeInfo(f"<{name} id>", name, "", 0)
    if len(found) != 1:
        raise infra_ops.InfraError(f"expected exactly one volume named {name}, found {len(found)}")
    return found[0]


@volume_app.command("snapshot")
def volume_snapshot(
    ctx: typer.Context,
    role: Annotated[Role, typer.Argument(help="Machine whose data volume is snapshotted.")],
) -> None:
    """Take a Cinder snapshot of a role's data volume, even while it is attached.

    The snapshot is crash-consistent (like a power cut): Postgres recovers from it. Take
    one before any risky operation.

    Example: ff-ops volume snapshot db
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        volume = infra_ops.volume_of_role(session.deployment, role)
        info = _single_volume(app_ctx, session, volume.name)
        name = volume_ops.snapshot_name(volume, datetime.now(UTC))
        result = app_ctx.runner.run(volume_ops.snapshot_command(session.cli, info.id, name))
        snapshot = parse_json(result) or {}
        console.print(
            f"[green]✔[/] snapshot {name} requested ({snapshot.get('id', 'dry-run')}, "
            f"status {snapshot.get('status', '—')})"
        )
        check = volume_ops.snapshot_show_command(session.cli, name).display()
        console.print(f"    check it reaches 'available': {check}", style="dim", markup=False)


@volume_app.command("extend")
def volume_extend(
    ctx: typer.Context,
    role: Annotated[Role, typer.Argument(help="Machine whose data volume is grown.")],
    no_snapshot: Annotated[
        bool, typer.Option("--no-snapshot", help="Do not take a snapshot first.")
    ] = False,
    power_cycle: Annotated[
        bool,
        typer.Option(
            "--power-cycle",
            help="If the running VM does not see the new size, stop it and start it again "
            "(its services stopped cleanly first).",
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Grow a role's data volume to the size_gb of infra.yaml, while it stays in use.

    Raise size_gb in infra.yaml first. A snapshot is taken, the Cinder volume is extended
    while attached, then its filesystem is grown on the VM: nothing is stopped. A command
    that stopped half-way is run again; a volume cannot shrink.

    When the cloud does not tell the running VM about the new size, --power-cycle stops its
    services cleanly (for db, the stream too), stops the VM, starts it again, grows the
    filesystem and starts the services: a few minutes without them.

    Examples: ff-ops volume extend db    ·    ff-ops volume extend db --power-cycle
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        _refuse_dry_run(app_ctx)
        session = _session(app_ctx)
        deployment = session.deployment
        data = infra_ops.volume_of_role(deployment, role)
        config = deployment.infra.roles.of(role)
        mount = config.volume.mount if config.volume else ""
        info = _single_volume(app_ctx, session, data.name)
        extension = extend_ops.plan_extension(data, info, mount)
        if extension.grows:
            _extend_volume(app_ctx, session, extension, snapshot=not no_snapshot, yes=yes)
        else:
            console.print(f"[green]✔[/] {data.name} is already {extension.current_gb} GB")
        if not (extension.attached and config.enabled):
            console.print(
                f"[yellow]⚠[/] {data.name} is not attached to its VM: its filesystem is "
                f"grown when `ff-ops volume extend {role}` runs again, once it is"
            )
            return
        ssh_config = _ssh_config(app_ctx, refresh=False)
        console.print(f"grow the filesystem on {role} (online)…")
        wait_s = extend_ops.PROBE_WAIT_S if power_cycle else extend_ops.DEVICE_WAIT_S
        try:
            line = extend_ops.grow_filesystem(app_ctx.runner, ssh_config, extension, wait_s)
        except extend_ops.SizeNotSeenError:
            if not power_cycle:
                raise
            console.print("[yellow]⚠[/] the running VM does not see the new size")
            line = _power_cycle(app_ctx, session, ssh_config, extension, yes=yes)
        console.print(f"[green]✔[/] {extension.mount}: {line}", highlight=False)


def _power_cycle(
    app_ctx: AppContext,
    session: infra_ops.InfraSession,
    ssh_config: Path,
    extension: extend_ops.Extension,
    *,
    yes: bool,
) -> str:
    """Stop and start the VM of the volume, after confirmation; check its health after."""
    deployment = session.deployment
    role = extension.volume.role
    machines = [role, *extend_ops.stopped_first(role)]
    # The services are started again from the files in place: those of a deployment that
    # failed may name an image that does not exist.
    for machine, deployed in _fetch_deployed(app_ctx, ssh_config, machines).items():
        if not deployed.complete:
            raise ValueError(
                f"the last deployment of {machine} failed: run ff-ops update {machine} first, "
                "or its services may not start again"
            )
    console.print(
        f"stops the services of {', '.join(machines)} cleanly, then the {role} VM, starts it "
        "again, grows the filesystem and starts the services (a few minutes)"
    )
    _confirmed(app_ctx, yes=yes)
    line = extend_ops.power_cycle(
        app_ctx.runner,
        session.cli,
        ssh_config,
        extension,
        deployment.infra,
        echo=lambda text: console.print(text, style="dim", markup=False),
        sleep=app_ctx.sleep,
    )
    context = _deploy_context(app_ctx, deployment, ssh_config, deployment.infra.images.tag)
    findings = [f for machine in machines for f in deploy_ops.role_findings(context, machine)]
    _print_findings(findings)
    if _any_error(findings):
        raise ValueError(f"the filesystem is grown ({line}), but a service is unhealthy")
    return line


def _extend_volume(
    app_ctx: AppContext,
    session: infra_ops.InfraSession,
    extension: extend_ops.Extension,
    *,
    snapshot: bool,
    yes: bool,
) -> None:
    """Check the quotas, ask, take the snapshot, then extend the Cinder volume."""
    data = extension.volume
    quotas = parse_json(app_ctx.runner.run(volume_ops.quota_command(session.cli)))
    findings = extend_ops.quota_findings(
        volume_ops.parse_quotas(quotas), extension, snapshot=snapshot
    )
    _print_findings(findings)
    if _any_error(findings):
        raise infra_ops.InfraError("refused: not enough quota")
    console.print(
        f"{data.name}: {extension.current_gb} GB → {extension.target_gb} GB, "
        f"{'after a snapshot' if snapshot else 'WITHOUT a snapshot'}"
    )
    if not yes and not app_ctx.confirm(f"Extend {data.name}? It cannot shrink back."):
        raise infra_ops.InfraError("cancelled")
    if snapshot:
        name = volume_ops.snapshot_name(data, datetime.now(UTC))
        command = volume_ops.snapshot_command(
            session.cli, extension.volume_id, name, "taken by ff-ops volume extend"
        )
        console.print(f"snapshot {name}…", highlight=False)
        volume_ops.create_snapshot(app_ctx.runner, command, name, session.cli, app_ctx.sleep)
    console.print("extend the Cinder volume…")
    command = volume_ops.extend_command(session.cli, extension.volume_id, extension.target_gb)
    app_ctx.runner.run(command)
    extend_ops.wait_extended(app_ctx.runner, session.cli, extension, app_ctx.sleep)
    console.print(f"[green]✔[/] {data.name} is {extension.target_gb} GB")


def _find_snapshots(session: infra_ops.InfraSession) -> list[volume_ops.SnapshotInfo]:
    """List the snapshots of the instance's data volumes, newest first.

    Those in use and those replaced by a restore; of no other volume.
    """
    found = []
    listing = session.runner.run(volume_ops.list_command(session.cli))
    existing = volume_ops.parse_volume_list(parse_json(listing))
    for volume in data_volumes(session.deployment.infra):
        replaced = volume_ops.replaced_prefix(volume)
        for info in existing:
            if info.name != volume.name and not info.name.startswith(replaced):
                continue
            result = session.runner.run(volume_ops.snapshot_list_command(session.cli, info.id))
            found += volume_ops.parse_snapshot_list(parse_json(result), info.id, volume.role)
    return sorted(found, key=lambda snapshot: snapshot.created_at, reverse=True)


def _snapshot_table(env: str, snapshots: list[volume_ops.SnapshotInfo]) -> Table:
    """Render snapshots of the data volumes."""
    table = Table(title="Snapshots of the data volumes")
    table.add_column("role")
    # A name is meant to be copied: it must stay whole.
    table.add_column("snapshot", no_wrap=True)
    for column in ("taken", "size", "status", "created (UTC)"):
        table.add_column(column)
    table.add_column("ID", no_wrap=True)
    for snapshot in snapshots:
        target = volume_ops.premigrate_target(env, snapshot)
        table.add_row(
            str(snapshot.role),
            snapshot.name,
            f"before the migration to {target}" if target else "by hand",
            f"{snapshot.size_gb} GB",
            snapshot.status,
            snapshot.created_at[:19].replace("T", " "),
            snapshot.id,
        )
    return table


@volume_app.command("snapshots")
def volume_snapshots(
    ctx: typer.Context,
    prune: Annotated[
        bool,
        typer.Option("--prune", help="Offer to delete the oldest pre-migration snapshots."),
    ] = False,
) -> None:
    """List the snapshots of the data volumes, newest first.

    Only those taken of this instance's volumes: the project may hold others. With --prune,
    the pre-migration snapshots beyond the 3 newest are deleted, after confirmation; a
    snapshot taken by hand never is.

    Examples: ff-ops volume snapshots    ·    ff-ops volume snapshots --prune
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        env = session.deployment.infra.env
        snapshots = _find_snapshots(session)
        if not snapshots:
            console.print("no snapshot of the data volumes")
            return
        console.print(_snapshot_table(env, snapshots))
        old = volume_ops.prunable(env, snapshots)
        if not old:
            return
        console.print(f"pre-migration snapshots beyond the {volume_ops.KEPT_SNAPSHOTS} newest:")
        for snapshot in old:
            console.print(f"  {snapshot.name} ({snapshot.id})", markup=False)
        if not prune:
            console.print("    → ff-ops volume snapshots --prune", style="dim")
            return
        if not app_ctx.confirm(f"Delete these {len(old)} snapshots? It cannot be undone."):
            raise infra_ops.InfraError("cancelled")
        for snapshot in old:
            app_ctx.runner.run(volume_ops.snapshot_delete_command(session.cli, snapshot.id))
            console.print(f"[green]✔[/] {snapshot.name}: deletion requested")


# -------------------------------------------------------------------------------- db


def _refuse_losses(restore: restore_ops.Restore, *, accepted: bool) -> None:
    """Refuse to lose rows written since the snapshot, unless the operator accepts it.

    Raises
    ------
    RestoreError
        Rows would be lost, or it cannot be known.
    """
    before = insertions_ops.from_properties(restore.snapshot.properties)
    now = insertions_ops.read(restore.runner, restore.config) or {}
    lost = insertions_ops.since(before, now)
    if lost == {}:
        console.print("[green]✔[/] no row was inserted since the snapshot")
        return
    if lost is None:
        console.print(
            "[yellow]⚠[/] what was inserted since the snapshot is unknown (no counter recorded "
            "with it, database unreachable, or Postgres crashed)"
        )
    else:
        console.print("[yellow]⚠[/] inserted since the snapshot, and lost by the restore:")
        for table, count in lost.items():
            console.print(f"  {table}: {count} rows")
        if "observations" in lost:
            console.print(
                "  the nightly sync will fail as long as the tracker refers to lost observations"
            )
    if not accepted:
        raise restore_ops.RestoreError(
            "refused: nothing was touched. Prefer a fixed version; --lose-recent-data restores "
            "anyway"
        )


def _start_version(app_ctx: AppContext, restore: restore_ops.Restore) -> bool:
    """Start the last version that suits the restored schema; return whether it is healthy."""
    context, config, runner = restore.context, restore.config, restore.runner
    infra = restore.session.deployment.infra
    current = fink_config_ops.fetch_files(runner, config, Role.COMPUTE)
    history = fink_config_ops.fetch_history(runner, config, Role.COMPUTE)
    chosen = restore_ops.suitable_version(runner, config, [current, *history])
    if chosen is None or chosen.record is None:
        raise restore_ops.RestoreError(
            "the database is restored, but no version of the compute's history is known to run "
            "on it: choose one, then ff-ops update --tag <version>"
        )
    tag = chosen.record.tag
    console.print(f"version that suits the restored database: [bold]{tag}[/]")
    healthy = True
    for role in deploy_ops.ordered_roles(infra, None):
        if role == Role.DB:
            continue
        console.print(f"[bold]{role}[/]")
        running = (
            current if role == Role.COMPUTE else fink_config_ops.fetch_files(runner, config, role)
        )
        entry = chosen
        if role != Role.COMPUTE:
            entries = [running, *fink_config_ops.fetch_history(runner, config, role)]
            matching = [
                e for e in entries if e.complete and e.record is not None and e.record.tag == tag
            ]
            entry = matching[0] if matching else running
        if entry is running or entry.record is None:
            runner.run(upgrade_ops.start_command(config, role, infra))
            findings = deploy_ops.role_findings(context, role)
        else:
            own = dataclasses.replace(context, tag=tag)
            findings = deploy_ops.deploy_role(own, role, entry.files)
        _print_findings(findings)
        healthy = healthy and not _any_error(findings)
    if tag != infra.images.tag:
        console.print(f"    next: set images.tag to {tag} in infra.yaml", style="dim")
    return healthy


@db_app.command("restore")
def db_restore(
    ctx: typer.Context,
    snapshot: Annotated[
        str, typer.Argument(help="Name or ID of the snapshot (ff-ops volume snapshots).")
    ],
    lose_recent_data: Annotated[
        bool,
        typer.Option(
            "--lose-recent-data", help="Restore even if rows written since would be lost."
        ),
    ] = False,
) -> None:
    """Take the database back to a snapshot, and start the version that suits it.

    A new volume is created from the snapshot and takes the place of the one in use, which is
    renamed and kept. The stream, the explorer and Postgres are stopped meanwhile. Refused
    when rows were written since the snapshot. If it stops midway, run it again: it continues.

    Example: ff-ops db restore ffat-prod-premigrate-v1.2.0-20261201T093000Z
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        _refuse_dry_run(app_ctx)
        session = _session(app_ctx)
        deployment = session.deployment
        config = _ssh_config(app_ctx, refresh=False)
        volume_config = deployment.infra.roles.db.volume
        if volume_config is None:
            raise infra_ops.InfraError("the db machine has no data volume")
        restore = restore_ops.Restore(
            session=session,
            context=_deploy_context(app_ctx, deployment, config, deployment.infra.images.tag),
            data=infra_ops.volume_of_role(deployment, Role.DB),
            mount=volume_config.mount,
            snapshot=restore_ops.choose_snapshot(_find_snapshots(session), snapshot),
            now=datetime.now(UTC),
            sleep=app_ctx.sleep,
        )
        healthy = _run_restore(app_ctx, restore, accepted=lose_recent_data)
    if not healthy:
        raise typer.Exit(code=1)


def _run_restore(app_ctx: AppContext, restore: restore_ops.Restore, *, accepted: bool) -> bool:
    """Check, confirm and run a restore from where it stands; return whether all is healthy."""
    state = restore_ops.progress(restore)
    stage, in_use, restored = state.stage, state.in_use, state.restored
    data, name = restore.data, restore.snapshot.name
    console.print(f"volume in use: {in_use.name} ({in_use.id})")
    if stage in (restore_ops.Stage.CREATE, restore_ops.Stage.SWAP) and in_use.name == data.name:
        _refuse_losses(restore, accepted=accepted)
    if stage != restore_ops.Stage.CREATE:
        console.print(f"[yellow]⚠[/] a restore from {name} was started: next, {stage}")
    console.print("stops the stream, the explorer and Postgres until the end")
    if app_ctx.prompt(f"type '{name}' to restore the database") != name:
        raise infra_ops.InfraError("cancelled")
    if restored is None:
        console.print("[bold]create the volume[/]")
        restored = restore_ops.create_volume(restore)
        restore.context.echo(f"  {restored.id}")
    if stage in (restore_ops.Stage.CREATE, restore_ops.Stage.SWAP):
        restore_ops.wait_available(restore, restored.id)
        restore_ops.preview(restore.session, data, restored.id)
        console.print("[bold]stop the services[/]")
        restore_ops.release_volume(restore, in_use)
    try:
        if stage in (restore_ops.Stage.CREATE, restore_ops.Stage.SWAP):
            console.print("[bold]swap the volumes[/]")
            restore_ops.swap_names(restore, in_use, restored)
        if stage != restore_ops.Stage.MOUNT:
            restore_ops.update_stacks(restore.session, data, restored.id)
        console.print("[bold]start the database[/]")
        restore_ops.start_database(restore, restored.id)
    except BaseException:
        console.print(
            "[red]✘[/] the restore stopped midway, the services stay stopped; to continue:"
        )
        console.print(f"    → ff-ops db restore {name}", style="dim")
        raise
    healthy = _start_version(app_ctx, restore)
    if in_use.id != restored.id:
        console.print(
            f"[green]✔[/] database restored from {name}; the replaced volume {in_use.id} is kept "
            f"({volume_ops.replaced_prefix(data)}…): delete it once everything is checked"
        )
    return healthy


# ---------------------------------------------------------------------- ssh and init


def _ssh_config(app_ctx: AppContext, *, refresh: bool) -> Path:
    """Return the generated ``ssh_config``, writing it from the servers stack if needed.

    Every command that talks to a machine (ssh, init, deploy, logs, tunnel, status) starts
    here. The file is normally already written by ``infra apply servers``: then no cloud
    call is made (and no OpenStack password is asked).
    """
    config = ssh_ops.ssh_config_path(app_ctx.paths.state_dir)
    if config.exists() and not refresh:
        return config
    # Missing (or --refresh): the bastion's public IP is read from the servers stack's
    # outputs, which needs the cloud.
    session = _session(app_ctx)
    name = naming.stack_name(session.deployment.infra.env, Stack.SERVERS)
    info = infra_ops.get_stack(session, name)
    if info is None or not info.healthy:
        raise infra_ops.InfraError(f"{name} is not deployed: run ff-ops infra apply servers")
    written = infra_ops.write_ssh_access(session, info, info)
    if written is None:
        raise infra_ops.InfraError(f"{name} exposes no public address yet")
    return written


@app.command("ssh", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def ssh(
    ctx: typer.Context,
    role: Annotated[Role, typer.Argument(help="Machine to connect to.")],
    refresh: Annotated[
        bool, typer.Option(help="Rewrite .state/ssh_config from the servers stack first.")
    ] = False,
) -> None:
    """Open a shell on a machine (through the bastion), or run a command after `--`.

    Examples: ff-ops ssh db    ·    ff-ops ssh compute -- docker ps
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        config = _ssh_config(app_ctx, refresh=refresh)
        result = app_ctx.runner.run(ssh_ops.ssh_command(config, role, ctx.args), check=False)
        if result.stdout:
            console.print(result.stdout, end="", markup=False, highlight=False)
        if result.stderr:
            error_console.print(result.stderr, end="", markup=False, highlight=False)
        if result.returncode:
            raise typer.Exit(code=result.returncode)


@app.command("init")
def init(
    ctx: typer.Context,
    roles: Annotated[
        list[Role] | None, typer.Argument(help="Machines to check (default: every enabled one).")
    ] = None,
) -> None:
    """Wait for the first boot (cloud-init) of the machines, then check them.

    Checks Docker, the data volume mount and the clock synchronisation. The bastion
    (explorer) is checked first, since the other machines are reached through it.

    Example: ff-ops init db
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        healthy = _run_init(app_ctx, roles)
    if not healthy:
        raise typer.Exit(code=1)


LONG_CHECK_S = 120.0
"""Checks allowed longer than this are announced before they start."""


def _run_init(app_ctx: AppContext, roles: list[Role] | None) -> bool:
    """Run the first-boot checks; return whether none failed."""
    failed = False
    infra = load_deployment(app_ctx.paths).infra
    config = _ssh_config(app_ctx, refresh=False)
    wanted = roles or [role for role, cfg in infra.roles.items() if cfg.enabled]
    ordered = sorted(set(wanted), key=lambda role: role != Role.EXPLORER)
    for role in ordered:
        console.print(f"[bold]{role}[/]")
        for check in ssh_ops.init_checks(infra, role):
            if check.timeout_s > LONG_CHECK_S:
                # cloud-init answers only once the first boot is over: minutes of silence.
                console.print(f"  waiting: {check.label} (may take several minutes)…", style="dim")
            command = ssh_ops.ssh_command(config, role, check.command, timeout_s=check.timeout_s)
            try:
                result = app_ctx.runner.run(command, check=False)
            except CommandError as error:
                result = CommandResult(returncode=1, stderr=str(error).splitlines()[0])
            finding = ssh_ops.evaluate_check(check, result)
            _print_findings([finding])
            failed = failed or finding.level == Level.ERROR
            if finding.level == Level.ERROR:
                break
    return not failed


# ---------------------------------------------------------------------- fink-fat config


@dataclass(frozen=True)
class _ConfigState:
    """What the ``config`` commands compare: ``deploy/`` and the machines."""

    deployment: Deployment
    ssh_config: Path
    local: dict[str, bytes]
    deployed: dict[Role, fink_config_ops.Deployed]

    @property
    def tags(self) -> dict[Role, str]:
        """Image tag running on each machine (``images.tag`` if never deployed)."""
        default = self.deployment.infra.images.tag
        return {r: d.record.tag if d.record else default for r, d in self.deployed.items()}


def _config_state(app_ctx: AppContext) -> _ConfigState:
    """Read the local configuration files, and those of the machines (one ssh call each)."""
    deployment = load_deployment(app_ctx.paths)
    local = fink_config_ops.local_config(app_ctx.paths)
    config = _ssh_config(app_ctx, refresh=False)
    roles = [
        role
        for role in deploy_ops.ordered_roles(deployment.infra, None)
        if role in fink_config_ops.CONFIG_ROLES
    ]
    if Role.COMPUTE not in roles:
        raise ValueError("the compute is disabled in infra.yaml: it holds the configuration")
    deployed = {r: fink_config_ops.fetch_files(app_ctx.runner, config, r) for r in roles}
    missing = [str(role) for role, found in deployed.items() if found.record is None]
    if missing and not app_ctx.dry_run:
        raise ValueError(f"never deployed: {', '.join(missing)} (run ff-ops deploy first)")
    return _ConfigState(deployment, config, local, deployed)


def _print_diff(lines: list[str]) -> None:
    """Print diff lines, coloured."""
    for line in lines:
        style = {"+": "green", "-": "red", "@": "cyan"}.get(line[:1], "")
        console.print(line, style=style, markup=False, highlight=False)


def _print_config_diff(state: _ConfigState, wanted: Mapping[str, bytes]) -> list[Role]:
    """Print the configuration diff of every machine; return those that differ."""
    changed = fink_config_ops.changed_roles(wanted, state.deployed, state.deployed)
    for role in changed:
        wanted_files = fink_config_ops.role_config(role, wanted)
        _print_diff(
            fink_config_ops.unified_diff(state.deployed[role].config, wanted_files, str(role))
        )
    return changed


def _validation_findings(
    app_ctx: AppContext,
    deployment: Deployment,
    config: Path,
    wanted: Mapping[str, bytes],
    tag: str,
) -> list[Finding]:
    """Check a configuration locally, then on the compute with the engine image ``tag``."""
    findings = fink_config_ops.local_findings(wanted)
    # No point in asking a machine about files already known to be wrong.
    if findings:
        return findings
    _registry_login(app_ctx, deployment, config, Role.COMPUTE)
    command = fink_config_ops.validate_command(
        config, deployment.infra.images.registry, tag, wanted
    )
    result = app_ctx.runner.run(command, check=False)
    return fink_config_ops.validation_findings(tag, result)


def _registry_login(app_ctx: AppContext, deployment: Deployment, config: Path, role: Role) -> None:
    """Log a machine in to the registry, if a token is set (private images)."""
    token = deployment.secrets.GHCR_READ_TOKEN
    if token is not None:
        registry = deployment.infra.images.registry
        app_ctx.runner.run(
            deploy_ops.login_command(config, role, registry, token.get_secret_value())
        )


def _check_config(
    app_ctx: AppContext, state: _ConfigState, wanted: Mapping[str, bytes], tag: str | None = None
) -> bool:
    """Check a configuration and its risks; print the findings.

    Parameters
    ----------
    app_ctx : AppContext
        Shared context.
    state : _ConfigState
        What the machines have.
    wanted : Mapping[str, bytes]
        Configuration to check.
    tag : str | None
        Version it must suit; ``None`` for the one deployed on the compute.

    Returns
    -------
    bool
        Whether nothing is in error.
    """
    risks = fink_config_ops.risk_findings(state.deployed[Role.COMPUTE].config, wanted)
    findings = risks + _validation_findings(
        app_ctx, state.deployment, state.ssh_config, wanted, tag or state.tags[Role.COMPUTE]
    )
    _print_findings(findings)
    return all(f.level != Level.ERROR for f in findings)


def _apply_config(
    app_ctx: AppContext, state: _ConfigState, wanted: Mapping[str, bytes], *, yes: bool
) -> None:
    """Show, check, confirm and deploy a configuration, on the machines that differ only."""
    changed = _print_config_diff(state, wanted)
    if not changed:
        console.print("[green]✔[/] every machine already has this configuration")
        return
    if not _check_config(app_ctx, state, wanted):
        raise ValueError("invalid configuration: nothing was sent")
    console.print(f"restarts fink-fat on: {', '.join(changed)} (images unchanged)")
    if not yes and not app_ctx.dry_run and not app_ctx.confirm("Proceed?"):
        raise infra_ops.InfraError("cancelled")
    context = _deploy_context(
        app_ctx, state.deployment, state.ssh_config, state.deployment.infra.images.tag
    )
    overrides = {role: fink_config_ops.role_config(role, wanted) for role in changed}
    if not _deploy_roles(context, overrides, state.tags):
        console.print("    → ff-ops config rollback", style="dim")
        raise typer.Exit(code=1)


@config_app.command("diff")
def config_diff(ctx: typer.Context) -> None:
    """Compare the fink-fat configuration of deploy/ with what the machines have.

    Example: ff-ops config diff
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        state = _config_state(app_ctx)
        if not _print_config_diff(state, state.local):
            console.print("[green]✔[/] the machines have the configuration of deploy/")


@config_app.command("edit")
def config_edit(
    ctx: typer.Context,
    file: Annotated[
        fink_config_ops.ConfigFile, typer.Argument(help="Which file (engine, stream).")
    ],
    editor: Annotated[
        str | None,
        typer.Option(
            "--editor", "-e", help="Editor to use, e.g. code (default: $VISUAL, $EDITOR, vi)."
        ),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option(help="Version the file must suit (default: the deployed one)."),
    ] = None,
) -> None:
    """Open a configuration file in an editor, then check it and show what would change.

    The checks start once the file is closed in the editor. Nothing is sent to the machines:
    ff-ops config push does it.

    Examples: ff-ops config edit engine    ·    ff-ops config edit engine -e code
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        path = file.local_path(app_ctx.paths)
        app_ctx.runner.run(fink_config_ops.editor_command(path, os.environ, editor))
        state = _config_state(app_ctx)
        if not _print_config_diff(state, state.local):
            console.print("[green]✔[/] the machines already have this configuration")
            return
        if not _check_config(app_ctx, state, state.local, tag):
            raise ValueError(f"fix it with: ff-ops config edit {file}")
        following = f"ff-ops update --tag {tag}" if tag else "ff-ops config push"
        console.print(f"    next: {following}", style="dim")


@config_app.command("push")
def config_push(
    ctx: typer.Context,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Send the fink-fat configuration of deploy/ to the machines that have another one.

    Shown as a diff, checked (YAML, risky parameters, `fink-fat config check`) and confirmed
    first. The image tags do not change; a new compose file of deploy/ is sent along.

    Example: ff-ops config push
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        state = _config_state(app_ctx)
        _apply_config(app_ctx, state, state.local, yes=yes)


def _history_table(entries: list[fink_config_ops.Deployed]) -> Table:
    """Render deployments, newest first, each with what it changed from the one before."""
    table = Table(title="configuration deployed on the compute")
    # An entry is named after its date (UTC): it must stay whole, to be copied.
    table.add_column("entry (UTC date)", no_wrap=True)
    table.add_column("images")
    table.add_column("changed parameters", overflow="fold")
    for index, entry in enumerate(entries):
        if index + 1 < len(entries):
            changes = fink_config_ops.config_changes(entries[index + 1].config, entry.config)
            changed = "\n".join(changes) or "—"
        else:
            changed = "(oldest kept)"
        record = entry.record
        table.add_row(
            entry.name or "running",
            record.tag if record else "—",
            escape(changed),
        )
    return table


@config_app.command("history")
def config_history(
    ctx: typer.Context,
    entry: Annotated[
        str | None,
        typer.Argument(help="Show the diff from this entry to what runs now."),
    ] = None,
) -> None:
    """List the deployments kept on the compute, with the parameters each one changed.

    With an entry: the full diff from that entry to what runs now.

    Examples: ff-ops config history    ·    ff-ops config history 20260102T030405Z
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        config = _ssh_config(app_ctx, refresh=False)
        running = fink_config_ops.fetch_files(app_ctx.runner, config, Role.COMPUTE)
        history = fink_config_ops.fetch_history(app_ctx.runner, config, Role.COMPUTE)
        if entry is None:
            # Until the next deployment, the running one has no copy in the history; after a
            # failed deployment it has one, which then differs from the files in place.
            console.print(_history_table([running, *history]))
            return
        chosen = fink_config_ops.find_entry(history, entry)
        lines = fink_config_ops.unified_diff(chosen.config, running.config, entry)
        _print_diff(lines)
        if not lines:
            console.print("[green]✔[/] same configuration as what runs now")


@config_app.command("rollback")
def config_rollback(
    ctx: typer.Context,
    to: Annotated[
        str | None,
        typer.Option(help="History entry to restore (default: the last different one)."),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Restore an earlier fink-fat configuration on the machines (images unchanged).

    The files of deploy/ are left as they are: ff-ops status then shows a drift, until they
    are fixed and pushed. A rollback does not undo what the tracker did in between.

    Examples: ff-ops config rollback    ·    ff-ops config rollback --to 20260102T030405Z
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        state = _config_state(app_ctx)
        history = fink_config_ops.fetch_history(app_ctx.runner, state.ssh_config, Role.COMPUTE)
        current = state.deployed[Role.COMPUTE].config
        target = fink_config_ops.rollback_target(history, current, to)
        console.print(f"configuration of the deployment [bold]{target.name}[/]")
        _apply_config(app_ctx, state, target.config, yes=yes)
        if target.config != state.local:
            console.print(
                "[yellow]⚠[/] deploy/config differs from what now runs: fix it, then "
                "ff-ops config push"
            )


# ------------------------------------------------------------------- deploy, logs, tunnel


def _deploy_context(
    app_ctx: AppContext, deployment: Deployment, config: Path, tag: str
) -> deploy_ops.DeployContext:
    """Build what ``deploy_role`` needs; every role it deploys shares one operation date."""
    return deploy_ops.DeployContext(
        deployment=deployment,
        paths=app_ctx.paths,
        ssh_config=config,
        runner=app_ctx.runner,
        tag=tag,
        now=lambda: datetime.now(UTC),
        echo=lambda line: console.print(line, style="dim", markup=False),
        dry_run=app_ctx.dry_run,
        operation=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _deploy_roles(
    context: deploy_ops.DeployContext,
    overrides: Mapping[Role, Mapping[str, bytes]],
    tags: Mapping[Role, str] | None = None,
) -> bool:
    """Deploy roles in the given order, stopping at the first unhealthy one.

    Parameters
    ----------
    context : deploy_ops.DeployContext
        Configuration, runner and options.
    overrides : Mapping[Role, Mapping[str, bytes]]
        Roles to deploy, in order, with the file contents replacing those of ``deploy/``.
    tags : Mapping[Role, str] | None
        Image tag of each role, when it is not the context's.

    Returns
    -------
    bool
        Whether every role is healthy.
    """
    for role, files in overrides.items():
        console.print(f"[bold]{role}[/]")
        # The 9 steps of one role (see the module docstring of deploy.py).
        own = dataclasses.replace(context, tag=(tags or {}).get(role, context.tag))
        findings = deploy_ops.deploy_role(own, role, files)
        _print_findings(findings)
        # A role in error stops here: deploying the compute against a db that does not
        # answer, or the explorer without its database, would only add failures.
        if _any_error(findings):
            console.print(f"[red]✘[/] {role} is unhealthy: deployment stopped")
            return False
    return True


@app.command("deploy")
def deploy(
    ctx: typer.Context,
    roles: Annotated[
        list[Role] | None,
        typer.Argument(help="Machines to deploy (default: every enabled one, db first)."),
    ] = None,
    tag: Annotated[
        str | None, typer.Option(help="Image tag to run (default: images.tag of infra.yaml).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Send the services' files to the machines, then pull and start the containers.

    Order: db (until Postgres accepts connections), compute, explorer; each role is checked
    before the next one starts, and a failed check stops the deployment. Running it again
    with nothing changed restarts nothing.

    Examples: ff-ops deploy    ·    ff-ops deploy explorer    ·    ff-ops deploy --tag v1.0.1
    """
    app_ctx: AppContext = ctx.obj
    # _fail_nicely turns the errors of a deployment step (CommandError, ValueError…) into
    # a red message and exit status 1, instead of a Python traceback.
    with _fail_nicely():
        healthy = _run_deploy(app_ctx, roles, tag, yes=yes)
    if not healthy:
        raise typer.Exit(code=1)


def _run_deploy(
    app_ctx: AppContext, roles: list[Role] | None, tag: str | None, *, yes: bool
) -> bool:
    """Check, confirm and deploy roles; return whether they are all healthy."""
    # Configuration (infra.yaml + infra.local.yaml + secrets.env), validated.
    deployment = load_deployment(app_ctx.paths)
    # The requested roles (all enabled ones by default), always as db → compute →
    # explorer, whatever the order typed on the command line.
    ordered = _ready_roles(app_ctx, deployment, roles)
    chosen = tag or deployment.infra.images.tag
    config = _ssh_config(app_ctx, refresh=False)
    console.print(f"deploy {', '.join(ordered)} with images tagged [bold]{chosen}[/]")
    # A missing image would be discovered once the files are in place.
    findings = _image_findings(app_ctx, deployment, config, dict.fromkeys(ordered, chosen))
    # A configuration written for another version would leave the stream restarting in a
    # loop. The explorer uses the same engine file as the compute.
    if Role.COMPUTE in ordered and not _any_error(findings):
        local = fink_config_ops.local_config(app_ctx.paths)
        findings += _validation_findings(app_ctx, deployment, config, local, chosen)
        if not _any_error(findings):
            findings += _deploy_schema_findings(app_ctx, config, chosen)
    _print_findings(findings)
    if _any_error(findings):
        raise ValueError("deployment refused: no machine was touched")
    # No question in dry-run mode: nothing will really happen.
    if not yes and not app_ctx.dry_run and not app_ctx.confirm("Proceed?"):
        raise infra_ops.InfraError("cancelled")
    # Everything deploy_role needs; app_ctx.runner decides whether the commands are
    # really run (SubprocessRunner), only printed (--dry-run) or faked (tests).
    context = _deploy_context(app_ctx, deployment, config, chosen)
    return _deploy_roles(context, {role: {} for role in ordered})


def _ready_roles(
    app_ctx: AppContext, deployment: Deployment, roles: list[Role] | None
) -> list[Role]:
    """Order the roles to deploy, checking that every file they need exists.

    Checked BEFORE the first machine is touched: a missing stream.yaml must not be
    discovered after the db is redeployed.
    """
    ordered = deploy_ops.ordered_roles(deployment.infra, roles)
    missing = deploy_ops.missing_files(ordered, app_ctx.paths)
    if missing:
        raise ValueError(deploy_ops.missing_files_message(missing))
    return ordered


# --------------------------------------------------------------------- update, rollback


def _print_plan_diff(plan: release_ops.RolePlan) -> None:
    """Print one role's plan, with the diff of the files that change."""
    console.print(plan.describe(), markup=False)
    wanted = {name: plan.files.get(name, b"") for name in plan.changed_files}
    before = {name: plan.before.files.get(name, b"") for name in plan.changed_files}
    _print_diff(fink_config_ops.unified_diff(before, wanted, str(plan.role)))


def _schema_findings(app_ctx: AppContext, config: Path, tag: str) -> list[Finding]:
    """Compare the database schema with the engine image ``tag``."""
    result = app_ctx.runner.run(schema_ops.schema_command(config, tag), check=False)
    return schema_ops.schema_findings(tag, result)


def _deploy_schema_findings(app_ctx: AppContext, config: Path, tag: str) -> list[Finding]:
    """Refuse to deploy an image that would migrate the database without a snapshot.

    An unreadable schema says nothing: a first deployment has neither database nor compose
    project yet.
    """
    result = app_ctx.runner.run(schema_ops.schema_command(config, tag), check=False)
    state = schema_ops.parse_schema(result.stdout) if result.ok else None
    if state is None or not (state.migrates or state.conflicts):
        return []
    return schema_ops.schema_findings(tag, result)


def _any_error(findings: Iterable[Finding]) -> bool:
    """Whether a finding is an error."""
    return any(finding.level == Level.ERROR for finding in findings)


def _image_findings(
    app_ctx: AppContext, deployment: Deployment, config: Path, tags: Mapping[Role, str]
) -> list[Finding]:
    """Pull the fink-fat image of each machine in advance; the db has none."""
    findings = []
    registry = deployment.infra.images.registry
    for role, tag in tags.items():
        if role in release_ops.ROLE_IMAGES:
            _registry_login(app_ctx, deployment, config, role)
            command = release_ops.prefetch_command(config, registry, role, tag)
            result = app_ctx.runner.run(command, check=False)
            findings.append(release_ops.prefetch_finding(role, tag, result))
    return findings


def _update_findings(
    app_ctx: AppContext, deployment: Deployment, config: Path, plans: list[release_ops.RolePlan]
) -> tuple[list[Finding], schema_ops.SchemaState | None]:
    """Run the checks of an update; they touch no service.

    Returns
    -------
    tuple[list[Finding], schema_ops.SchemaState | None]
        The findings, and the database schema seen by the target engine image (``None`` when
        it was not read).
    """
    tags = {plan.role: plan.tag for plan in plans if plan.checks_image}
    findings = _image_findings(app_ctx, deployment, config, tags)
    # The next checks run the target image: without it, they would only repeat the error.
    compute = next((plan for plan in plans if plan.role == Role.COMPUTE), None)
    if compute is None or _any_error(findings):
        return findings, None
    wanted = fink_config_ops.role_config(Role.COMPUTE, compute.files)
    findings += fink_config_ops.risk_findings(compute.before.config, wanted)
    findings += _validation_findings(app_ctx, deployment, config, wanted, compute.tag)
    if not compute.checks_image:
        return findings, None
    result = app_ctx.runner.run(schema_ops.schema_command(config, compute.tag), check=False)
    findings += schema_ops.schema_findings(compute.tag, result, migrating=True)
    state = schema_ops.parse_schema(result.stdout) if result.ok else None
    if state is not None and state.migrates and not compute.before.complete:
        # The failed migration would start its files again, not those of a working version.
        findings.append(
            Finding(
                Level.ERROR,
                "the last deployment of compute failed: there is no working version to go back "
                "to if the migration fails",
                "ff-ops update compute --tag <the previous version>",
            )
        )
    return findings, state


def _restore_point(
    app_ctx: AppContext, tag: str
) -> tuple[migration_ops.RestorePoint, list[Finding]]:
    """Prepare the snapshot taken before a migration; nothing is created yet."""
    session = _session(app_ctx)
    volume = infra_ops.volume_of_role(session.deployment, Role.DB)
    info = _single_volume(app_ctx, session, volume.name)
    quotas = parse_json(app_ctx.runner.run(volume_ops.quota_command(session.cli)))
    findings = migration_ops.quota_findings(volume_ops.parse_quotas(quotas), info.size_gb)
    env = session.deployment.infra.env
    name = migration_ops.premigrate_name(env, tag, datetime.now(UTC))
    return migration_ops.RestorePoint(session.cli, info.id, name), findings


def _migrate(
    app_ctx: AppContext,
    context: deploy_ops.DeployContext,
    tag: str,
    point: migration_ops.RestorePoint,
) -> None:
    """Migrate the database; on failure, show the state of what was started again."""
    console.print("[bold]database migration[/]")
    try:
        migration_ops.migrate_database(context, tag, point, app_ctx.sleep)
    except migration_ops.MigrationError as error:
        console.print(str(error), style="red", markup=False, highlight=False)
        for role in (Role.DB, Role.COMPUTE):
            _print_findings(deploy_ops.role_findings(context, role))
        raise ValueError("migration failed: update stopped, see ff-ops status") from error


def _fetch_deployed(
    app_ctx: AppContext, config: Path, roles: list[Role]
) -> dict[Role, fink_config_ops.Deployed]:
    """Read what each machine runs; every one must have been deployed."""
    found = {r: fink_config_ops.fetch_files(app_ctx.runner, config, r) for r in roles}
    missing = [str(role) for role, deployed in found.items() if deployed.record is None]
    if missing:
        raise ValueError(f"never deployed: {', '.join(missing)} (run ff-ops deploy first)")
    return found


def _confirmed(app_ctx: AppContext, *, yes: bool) -> None:
    """Ask the operator to go on, or stop."""
    if not yes and not app_ctx.confirm("Proceed?"):
        raise infra_ops.InfraError("cancelled")


@app.command("update")
def update(
    ctx: typer.Context,
    roles: Annotated[
        list[Role] | None, typer.Argument(help="Machines to update (default: every enabled one).")
    ] = None,
    tag: Annotated[
        str | None, typer.Option(help="Image tag to run (default: images.tag of infra.yaml).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Update the machines to a tag and to the files of deploy/, undoing what fails.

    Plan and diff, checks (images published, configuration valid for the target version,
    database schema), confirmation, then db, compute, explorer. Only what changed is
    deployed. A machine that fails its health checks goes back to its previous image and
    files, and the update stops.

    When the target migrates the database: the stream and Postgres are stopped and a snapshot
    of the database volume is taken first. Once the migration is applied, the compute cannot
    go back to its previous image.

    Examples: ff-ops update --tag v1.1.0    ·    ff-ops update
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        _refuse_dry_run(app_ctx)
        deployment = load_deployment(app_ctx.paths)
        ordered = _ready_roles(app_ctx, deployment, roles)
        chosen = tag or deployment.infra.images.tag
        config = _ssh_config(app_ctx, refresh=False)
        deployed = _fetch_deployed(app_ctx, config, ordered)
        plans = []
        for role in ordered:
            files = deploy_ops.bundle_files(role, deployment, app_ctx.paths)
            plan = release_ops.plan_role(role, deployed[role], chosen, files)
            _print_plan_diff(plan)
            plans += [plan] if plan.needed else []
        if not plans:
            console.print(f"[green]✔[/] everything already runs {chosen}")
            return
        findings, schema = _update_findings(app_ctx, deployment, config, plans)
        _print_findings(findings)
        if _any_error(findings):
            raise ValueError("update refused: no machine was touched")
        point = None
        if schema is not None and schema.migrates:
            point, findings = _restore_point(app_ctx, chosen)
            _print_findings(findings)
            if _any_error(findings):
                raise ValueError("update refused: no machine was touched")
        _confirmed(app_ctx, yes=yes)
        context = _deploy_context(app_ctx, deployment, config, chosen)
        migrated = False
        for plan in plans:
            if plan.role == Role.COMPUTE and point is not None:
                _migrate(app_ctx, context, chosen, point)
                migrated = True
            try:
                _apply_plan(context, plan)
            except (CommandError, ValueError):
                if migrated and point is not None:
                    console.print(
                        "[yellow]⚠[/] the migration stays applied. Fix the new version, or go "
                        "back to the database before it:"
                    )
                    console.print(f"    → ff-ops db restore {point.name}", style="dim")
                raise
        if chosen != deployment.infra.images.tag:
            console.print(f"    next: set images.tag to {chosen} in infra.yaml", style="dim")


def _apply_plan(context: deploy_ops.DeployContext, plan: release_ops.RolePlan) -> None:
    """Apply one role's plan, reporting a failure and its undoing; stop on failure."""
    console.print(f"[bold]{plan.role}[/]")
    history = fink_config_ops.fetch_history(context.runner, context.ssh_config, plan.role)
    previous = release_ops.previous_deployment(plan.before, history)
    if previous is not None and _refuses_database(context, plan, previous):
        previous = None
    outcome = release_ops.apply_role(context, plan, previous)
    _print_findings(outcome.findings)
    if outcome.ok:
        return
    console.print(outcome.logs, style="dim", markup=False, highlight=False)
    if outcome.restored_findings is None:
        raise ValueError(
            f"{plan.role} is unhealthy and has no version to go back to: update stopped"
        )
    console.print(f"back to {outcome.restored} and its files:")
    _print_findings(outcome.restored_findings)
    if _any_error(outcome.restored_findings):
        raise ValueError(f"{plan.role} is still unhealthy after going back: update stopped")
    raise ValueError(f"{plan.role} failed and went back to {outcome.restored}: update stopped")


def _refuses_database(
    context: deploy_ops.DeployContext,
    plan: release_ops.RolePlan,
    previous: fink_config_ops.Deployed,
) -> bool:
    """Whether the engine image of ``previous`` is known not to run on the database any more."""
    record = previous.record
    if plan.role != Role.COMPUTE or record is None or record.tag == plan.tag:
        return False
    command = schema_ops.schema_command(context.ssh_config, record.tag)
    state = schema_ops.parse_schema(context.runner.run(command, check=False).stdout)
    if state is None or not state.conflicts:
        return False
    console.print(
        f"[yellow]⚠[/] fink-fat {record.tag} cannot run on this database any more: "
        "a failure will not be undone"
    )
    return True


def _refuse_dry_run(app_ctx: AppContext) -> None:
    """Stop a command whose plan depends on what the machines answer."""
    if app_ctx.dry_run:
        raise ValueError(
            "--dry-run reads nothing from the machines, so there is no plan to show: run the "
            "command without it, and answer no"
        )


@app.command("rollback")
def rollback(
    ctx: typer.Context,
    roles: Annotated[
        list[Role] | None,
        typer.Argument(help="Machines to take back (default: those of the last change)."),
    ] = None,
    to: Annotated[
        str | None, typer.Option(help="History entry to restore (with a single machine).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Go back to the deployment before the last change: images and files together.

    By default, only the machines that the last ff-ops command changed. Refused when the
    earlier image does not know the database's migrations. deploy/ and infra.yaml are left
    as they are: ff-ops status then shows the difference.

    Examples: ff-ops rollback    ·    ff-ops rollback compute --to 20260102T030405Z
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        _refuse_dry_run(app_ctx)
        if to is not None and len(roles or []) != 1:
            raise ValueError("--to names an entry of one machine: give that machine")
        deployment = load_deployment(app_ctx.paths)
        ordered = deploy_ops.ordered_roles(deployment.infra, roles)
        config = _ssh_config(app_ctx, refresh=False)
        targets = []
        for role, current in _fetch_deployed(app_ctx, config, ordered).items():
            history = fink_config_ops.fetch_history(app_ctx.runner, config, role)
            target = release_ops.rollback_target(role, current, history, to)
            targets += [target] if target is not None else []
        chosen = targets if roles else release_ops.last_change(targets)
        if not chosen:
            raise ValueError("no earlier, different deployment to go back to")
        for target in chosen:
            console.print(f"back to the deployment [bold]{target.name}[/]")
            _print_plan_diff(target.plan)
        findings = []
        for plan in (target.plan for target in chosen):
            if plan.role == Role.COMPUTE and plan.checks_image:
                findings += _schema_findings(app_ctx, config, plan.tag)
        _print_findings(findings)
        if _any_error(findings):
            raise ValueError("rollback refused: no machine was touched")
        _confirmed(app_ctx, yes=yes)
        context = _deploy_context(app_ctx, deployment, config, deployment.infra.images.tag)
        healthy = _deploy_roles(
            context,
            {target.plan.role: target.plan.files for target in chosen},
            {target.plan.role: target.plan.tag for target in chosen},
        )
        console.print(
            "[yellow]⚠[/] deploy/ and images.tag are unchanged: align them, or the next "
            "ff-ops update brings back what was undone"
        )
    if not healthy:
        raise typer.Exit(code=1)


@app.command("up")
def up(
    ctx: typer.Context,
    tag: Annotated[
        str | None, typer.Option(help="Image tag to run (default: images.tag of infra.yaml).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Build the whole instance: the three stacks, the first-boot checks, then the services.

    Every step is the command of the same name (infra apply, init, deploy), with its own
    preview and confirmation, and does nothing when it is already done: after a failure, run
    ff-ops up again.

    Example: ff-ops up --tag v1.0.0
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        # Before anything is created: what the last step needs.
        _ready_roles(app_ctx, load_deployment(app_ctx.paths), None)
        session = _session(app_ctx)
        for number, stack in enumerate(Stack, start=1):
            console.print(f"[bold]{number}/5 {stack}[/]")
            _apply_stack(app_ctx, session, stack, allow_replace=[], yes=yes)
        console.print("[bold]4/5 first boot[/]")
        if not _run_init(app_ctx, None):
            raise ValueError("a machine is not ready: fix it, then run ff-ops up again")
        console.print("[bold]5/5 services[/]")
        healthy = _run_deploy(app_ctx, None, tag, yes=yes)
    if not healthy:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- logs, tunnel


@app.command("logs")
def logs(
    ctx: typer.Context,
    role: Annotated[Role, typer.Argument(help="Machine whose services are shown.")],
    service: Annotated[
        str | None,
        typer.Argument(help="One service: postgres, stream, app, caddy or pgadmin."),
    ] = None,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Stream new lines.")] = False,
    tail: Annotated[int, typer.Option(help="Past lines per service.")] = 200,
) -> None:
    """Show the logs of a machine's containers.

    The stream also writes daily log files under /srv/finkfat/storage on the compute.

    Examples: ff-ops logs compute -f    ·    ff-ops logs explorer caddy --tail 50
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        config = _ssh_config(app_ctx, refresh=False)
        # ssh … 'cd /opt/finkfat && docker compose logs …', interactive: the lines go
        # straight to this terminal, nothing is captured.
        command = deploy_ops.logs_command(config, role, service, follow=follow, tail=tail)
        result = app_ctx.runner.run(command, check=False)
        # With --follow, Ctrl-C ends ssh with a non-zero status: that is not an error.
        if result.returncode and not follow:
            raise typer.Exit(code=result.returncode)


@app.command("tunnel")
def tunnel(
    ctx: typer.Context,
    target: Annotated[
        TunnelTarget, typer.Argument(help="Service to reach: pgadmin or admin (explorer).")
    ] = TunnelTarget.PGADMIN,
    port: Annotated[
        int | None, typer.Option(help="Local port (default: the service's own port).")
    ] = None,
) -> None:
    """Forward a private web UI to this machine, until Ctrl-C.

    pgadmin: pgAdmin answers on http://localhost:5050 (login: the e-mail shown, the
    PGADMIN_PASSWORD of secrets.env). Its Postgres server is the db's private address.

    admin: the admin explorer answers on http://localhost:8081, with the actions the
    public explorer hides (orbit fits saved, cross-matches, ADES export, bulk jobs).

    Examples: ff-ops tunnel pgadmin    ·    ff-ops tunnel admin
    """
    app_ctx: AppContext = ctx.obj
    local_port = port or target.remote_port
    with _fail_nicely():
        deployment = load_deployment(app_ctx.paths)
        config = _ssh_config(app_ctx, refresh=False)
        if target is TunnelTarget.ADMIN:
            detail = "admin explorer"
        else:
            db = deployment.infra.roles.db.fixed_ip
            detail = (
                f"login {deploy_ops.PGADMIN_EMAIL}; "
                f"server {db}:{deploy_ops.POSTGRES_PORT}, user {deploy_ops.POSTGRES_USER}"
            )
        console.print(f"{target} on http://localhost:{local_port} — {detail}. Ctrl-C to stop.")
        # ssh -N -L: no remote command, only the port forwarding, until Ctrl-C. pgAdmin and
        # the admin explorer listen on the explorer's loopback, never on a public port.
        command = ssh_ops.tunnel_command(config, local_port, target.remote_port)
        app_ctx.runner.run(command, check=False)


# ------------------------------------------------------------------------------ status


def _collect_status(app_ctx: AppContext) -> status_ops.StatusReport:
    """Gather what ``ff-ops status`` shows: VM states, machines over SSH, certificate."""
    # 1. The cloud: project check, then the state of every VM (one openstack call).
    session = _session(app_ctx)
    deployment = session.deployment
    infra, domain = deployment.infra, deployment.local.explorer_domain
    listing = app_ctx.runner.run(vm_ops.list_command(session.cli, infra.env))
    vms = status_ops.vm_states(infra, vm_ops.parse_server_list(parse_json(listing) or []))
    # 2. The machines: one ssh call each (skipped for a VM that is not ACTIVE), printing
    #    deployed.json, the containers, the disk usage and, on the db, the nightly sync.
    config = _ssh_config(app_ctx, refresh=False)
    statuses, sync = [], None
    for role in deploy_ops.ordered_roles(infra, None):
        status, raw = status_ops.collect_role(app_ctx.runner, config, role, infra, vms[role])
        statuses.append(status)
        if role == Role.DB and raw:
            sync = status_ops.parse_sync(status_ops.parse_sections(raw).get("sync", ""))
    # 3. What deploy/ would send now, to detect a configuration drift.
    fingerprints = {
        status.role: deploy_ops.local_fingerprint(status.role, deployment, app_ctx.paths)
        for status in statuses
    }
    expected = status_ops.Expected(infra.images.tag, fingerprints, domain)
    # 4. The certificate, seen from this machine as a visitor sees it.
    expiry = status_ops.read_certificate_expiry(app_ctx.runner, domain) if domain else None
    # 5. Pure: everything above turned into a table and findings.
    return status_ops.build_report(
        statuses, expected, sync=sync, certificate_expiry=expiry, now=datetime.now(UTC)
    )


def _services_cell(status: status_ops.RoleStatus) -> str:
    """Describe a machine's containers in one table cell."""
    if status.error:
        return f"[red]{status.error}[/]"
    if not status.services:
        return "—"
    return "\n".join(
        f"{service.name} {'[green]✔[/]' if service.ok else '[red]✘[/]'} {service.status}"
        for service in status.services
    )


def _status_table(report: status_ops.StatusReport, expected_tag: str) -> Table:
    """Render the per-machine part of the report."""
    table = Table(title=f"fink-fat — {datetime.now(UTC):%Y-%m-%d %H:%M} UTC")
    for column in ("role", "VM", "services", "version", "config", "disk"):
        table.add_column(column)
    for status in report.roles:
        record = status.record
        version = record.tag if record else "—"
        # The db runs no fink-fat image: its version is the one of the schema.
        if status.role == Role.DB:
            version = report.schema.describe() if report.schema else "—"
        elif record and record.tag != expected_tag:
            version += f"\n({expected_tag} wanted)"
        config = "—" if record is None else ("⚠ drift" if status.role in report.drifted else "✔")
        disk = "—" if status.disk_percent is None else f"{status.disk_percent}%"
        vm_style = "green" if status.vm_status == "ACTIVE" else "red"
        table.add_row(
            str(status.role),
            f"[{vm_style}]{status.vm_status}[/]",
            _services_cell(status),
            version,
            config,
            disk,
        )
    return table


def _report_json(report: status_ops.StatusReport) -> str:
    """Serialise the report for scripts (dates in ISO format)."""
    return json.dumps(dataclasses.asdict(report), default=str, indent=2)


@app.command("status")
def show_status(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Show the state of the instance in one table: VMs, containers, version, drift, disk.

    Also the last nightly sync of the trajectory tables and the HTTPS certificate. Exits
    with status 1 when something is in error.

    Example: ff-ops status
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        report = _collect_status(app_ctx)
        if as_json:
            console.print(_report_json(report), markup=False, highlight=False)
        else:
            expected_tag = load_deployment(app_ctx.paths).infra.images.tag
            console.print(_status_table(report, expected_tag))
            now = datetime.now(UTC)
            if report.sync:
                age = status_ops.format_age(now, report.sync.synced_at)
                state = status_ops.describe_stream(report, now)
                console.print(f"tracking: last synced night {report.sync.night} ({age} ago){state}")
            if report.certificate_expiry:
                days = (report.certificate_expiry - now).days
                console.print(f"certificate: expires in {days} days")
            _print_findings([f for f in report.findings if f.level != Level.OK])
            if not report.findings:
                console.print("[green]✔[/] everything is fine")
    if not report.healthy:
        raise typer.Exit(code=1)


# ------------------------------------------------------------------------------ doctor


def _doctor_findings(app_ctx: AppContext) -> list[Finding]:
    """Run every check of ``ff-ops doctor``; a failing step never hides the next ones."""
    findings: list[Finding] = []
    # 1. The three configuration files. An invalid configuration is reported, not raised,
    #    so that the checks below still run.
    try:
        deployment: Deployment | None = load_deployment(app_ctx.paths)
        findings.append(Finding(Level.OK, "infra.yaml, infra.local.yaml and secrets.env valid"))
    except ConfigError as error:
        deployment = None
        findings += [Finding(Level.ERROR, p, "ff-ops config check") for p in error.problems]
    # 2. Local only: secret files untracked and private, tools, SSH key, clouds.yaml mode.
    findings += check_sensitive_files(app_ctx.paths, app_ctx.runner)
    identity = deployment.local.ssh_identity_file if deployment else None
    findings += doctor_ops.local_checks(app_ctx.runner, app_ctx.openstack_binary, identity)
    # Without a valid configuration, the roles, the cloud profile and the SSH ranges are
    # unknown.
    if deployment is None:
        return findings
    # compose/ and config/ files of the enabled roles, stream.yaml included.
    enabled = deploy_ops.ordered_roles(deployment.infra, None)
    findings += deploy_ops.file_findings(enabled, app_ctx.paths)
    # 3. The cloud: profile and project (_session), then every endpoint of the catalog.
    try:
        session = _session(app_ctx)
    except (CommandError, ProjectMismatchError) as error:
        fix = "check the profile in ~/.config/openstack/clouds.yaml (and sshuttle)"
        findings.append(Finding(Level.ERROR, f"cloud profile: {error}", fix))
    else:
        findings += doctor_ops.cloud_checks(app_ctx.runner, session.cli)
    # 4. Is this machine's public IP among the ranges allowed to SSH into the bastion?
    cidrs = access_ops.effective_ssh_cidrs(deployment.local, _access_state(app_ctx))
    findings.append(doctor_ops.public_ip_check(app_ctx.runner, cidrs))
    return findings


@app.command("doctor")
def doctor(ctx: typer.Context) -> None:
    """Check this workstation and say how to fix each problem.

    Tools (openstack and its Heat plugin, ssh, gh), configuration files and their
    permissions, cloud profile and project, reachability of the OpenStack endpoints, SSH
    key, and whether the current public IP may reach the bastion. Exits with status 1
    when something is in error.

    Example: ff-ops doctor
    """
    app_ctx: AppContext = ctx.obj
    findings = _doctor_findings(app_ctx)
    _print_findings(findings)
    if _any_error(findings):
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------------- vm


@vm_app.command("list")
def vm_list(ctx: typer.Context) -> None:
    """List the VMs of this environment with their status and addresses.

    Example: ff-ops vm list
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        result = app_ctx.runner.run(vm_ops.list_command(session.cli, session.deployment.infra.env))
        table = Table(title="VMs")
        for column in ("name", "status", "addresses", "ID"):
            table.add_column(column)
        for server in vm_ops.parse_server_list(parse_json(result)):
            style = "green" if server.status == "ACTIVE" else "yellow"
            table.add_row(server.name, f"[{style}]{server.status}[/]", server.networks, server.id)
        console.print(table)


@vm_app.command("console")
def vm_console(
    ctx: typer.Context,
    role: Annotated[Role, typer.Argument(help="Machine whose console log is shown.")],
    lines: Annotated[int, typer.Option(help="Number of lines.")] = vm_ops.CONSOLE_LINES,
) -> None:
    """Show the end of a VM's console log (boot and cloud-init messages, even without SSH).

    Example: ff-ops vm console db --lines 200
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        command = vm_ops.console_command(session.cli, session.deployment.infra.env, role, lines)
        console.print(app_ctx.runner.run(command).stdout, markup=False, highlight=False)


def _power(ctx: typer.Context, role: Role, action: vm_ops.Power, yes: bool) -> None:
    """Reboot, stop or start a VM, after confirmation for reboot and stop."""
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        session = _session(app_ctx)
        name = naming.server_name(session.deployment.infra.env, role)
        if action != vm_ops.Power.START and not yes and not app_ctx.confirm(f"{action} {name}?"):
            raise infra_ops.InfraError("cancelled")
        command = vm_ops.power_command(session.cli, session.deployment.infra.env, role, action)
        app_ctx.runner.run(command)
        console.print(f"[green]✔[/] {action} {name} requested (ff-ops vm list shows its status)")


YesOption = Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")]
RoleArgument = Annotated[Role, typer.Argument(help="Which machine.")]


@vm_app.command("reboot")
def vm_reboot(ctx: typer.Context, role: RoleArgument, yes: YesOption = False) -> None:
    """Reboot a VM (soft reboot).

    Example: ff-ops vm reboot explorer
    """
    _power(ctx, role, vm_ops.Power.REBOOT, yes)


@vm_app.command("stop")
def vm_stop(ctx: typer.Context, role: RoleArgument, yes: YesOption = False) -> None:
    """Shut a VM down (its disks are kept).

    Example: ff-ops vm stop compute
    """
    _power(ctx, role, vm_ops.Power.STOP, yes)


@vm_app.command("upgrade")
def vm_upgrade(ctx: typer.Context, role: RoleArgument, yes: YesOption = False) -> None:
    """Install every package update on a machine, rebooting it if needed.

    Its services are stopped cleanly first, started again afterwards, then checked. The
    stream resumes where it stopped; the explorer is also the bastion, so no other machine
    can be reached while it reboots.

    Example: ff-ops vm upgrade compute
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        deployment = load_deployment(app_ctx.paths)
        config = _ssh_config(app_ctx, refresh=False)
        _refuse_dry_run(app_ctx)
        # The services are started again from the files in place: those of a deployment that
        # failed may name an image that does not exist.
        if not _fetch_deployed(app_ctx, config, [role])[role].complete:
            raise ValueError(
                f"the last deployment of {role} failed: run ff-ops update {role} first, or its "
                "services may not start again"
            )
        console.print(f"stops the services of {role}, upgrades it, reboots it if needed")
        _confirmed(app_ctx, yes=yes)
        upgrade_ops.upgrade_role(
            app_ctx.runner,
            config,
            role,
            deployment.infra,
            echo=lambda line: console.print(line, style="dim", markup=False),
            sleep=app_ctx.sleep,
        )
        context = _deploy_context(app_ctx, deployment, config, deployment.infra.images.tag)
        findings = deploy_ops.role_findings(context, role)
        _print_findings(findings)
    if _any_error(findings):
        raise typer.Exit(code=1)


@vm_app.command("replace")
def vm_replace(
    ctx: typer.Context,
    role: RoleArgument,
    no_stop: Annotated[
        bool,
        typer.Option(
            "--no-stop",
            help="The machine does not answer: do not try to stop its services cleanly.",
        ),
    ] = False,
    no_snapshot: Annotated[
        bool, typer.Option("--no-snapshot", help="Do not snapshot its data volume first.")
    ] = False,
) -> None:
    """Replace a role's VM by a new one, keeping its data volume.

    The recovery of a broken machine. Its services are stopped cleanly (for db, the stream
    too), its data volume is snapshotted, the VM is shut down, then deleted with its boot
    disk; a new VM gets the same IP and the same data volume, is checked (init), then the
    version it ran is deployed again. infra.yaml is not modified. A replacement that stopped
    resumes when run again.

    Lost with the boot disk: the deployment history (rollback starts again from the new
    deployment) and the Docker volumes (the compute downloads its ephemeris again).

    Examples: ff-ops vm replace compute    ·    ff-ops vm replace compute --no-stop
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely(), _resumable(f"ff-ops vm replace {role}"):
        _refuse_dry_run(app_ctx)
        session = _session(app_ctx)
        ssh_config = _ssh_config(app_ctx, refresh=False)
        specs = replace_ops.servers_specs(
            session.deployment, role, infra_ops.upstream_outputs(session)
        )
        before = infra_ops.get_stack(session, specs.full.name)
        state_dir = app_ctx.paths.state_dir
        record = replace_ops.load_record(state_dir, role)
        if record is None or not record.deleted:
            record = _retire_vm(
                app_ctx, session, specs, ssh_config, role,
                tag=record.tag if record else None, stop=not no_stop, snapshot=not no_snapshot,
            )  # fmt: skip
        else:
            console.print(f"resume: the old {role} VM is already deleted")
        healthy = _bring_up_vm(app_ctx, session, specs, ssh_config, before=before, record=record)
    if not healthy:
        raise typer.Exit(code=1)


@contextmanager
def _resumable(command: str) -> Generator[None]:
    """Turn Ctrl-C into a message saying how to resume, and exit status 130."""
    try:
        yield
    except KeyboardInterrupt as interrupt:
        console.print(f"[yellow]⚠[/] interrupted: run `{command}` again to resume")
        raise typer.Exit(code=130) from interrupt


def _retire_vm(  # noqa: PLR0913 (CLI context, keyword-only options)
    app_ctx: AppContext,
    session: infra_ops.InfraSession,
    specs: replace_ops.ServersSpecs,
    ssh_config: Path,
    role: Role,
    *,
    tag: str | None,
    stop: bool,
    snapshot: bool,
) -> replace_ops.Replacement:
    """Present the replacement, have the VM name typed, then take the old VM out (I/O).

    ``tag`` is the version recorded by a replacement that stopped before the deletion;
    ``None`` reads it on the machine.
    """
    deployment = session.deployment
    infra = deployment.infra
    if not replace_ops.has_vm(infra_ops.get_stack(session, specs.full.name), role):
        raise replace_ops.ReplaceError(
            f"the servers stack has no {role} VM: ff-ops infra apply servers creates it"
        )
    tag = tag or _running_tag(app_ctx, ssh_config, role, infra.images.tag, reachable=stop)
    snapshot_of = None
    if snapshot and infra.roles.of(role).volume is not None:
        data = infra_ops.volume_of_role(deployment, role)
        info = _single_volume(app_ctx, session, data.name)
        quotas = parse_json(app_ctx.runner.run(volume_ops.quota_command(session.cli)))
        findings = migration_ops.quota_findings(volume_ops.parse_quotas(quotas), info.size_gb)
        _print_findings(findings)
        if _any_error(findings):
            raise infra_ops.InfraError("refused: no room for the snapshot (or --no-snapshot)")
        snapshot_of = (info.id, volume_ops.snapshot_name(data, datetime.now(UTC)))
    others = services_ops.stopped_first(role)
    name = naming.server_name(infra.env, role)
    console.print(f"[bold]replace {name}[/], then deploy [bold]{tag}[/] on the new one:")
    steps = [
        f"stop the services of {', '.join([str(role), *others])} cleanly" if stop else
        "do NOT stop the services (--no-stop): they are cut off",
        f"snapshot {snapshot_of[1]}" if snapshot_of else "no snapshot",
        f"shut {name} down, then delete it with its boot disk "
        f"({', '.join(sorted(specs.resources))})",
        "create a new VM: same IP, same data volume; init, then deploy",
        "lost: the deployment history of the machine, its Docker volumes",
    ]  # fmt: skip
    for step in steps:
        console.print(f"  - {step}", markup=False)
    if app_ctx.prompt(f"type '{name}' to confirm it may be destroyed") != name:
        raise infra_ops.InfraError("cancelled")
    replacement = replace_ops.Replacement(role, tag)
    replace_ops.save_record(app_ctx.paths.state_dir, replacement)
    replace_ops.retire_vm(
        session,
        specs,
        replace_ops.Retirement(role, ssh_config, stop, snapshot_of),
        echo=lambda text: console.print(text, style="dim", markup=False),
        sleep=app_ctx.sleep,
    )
    replacement = dataclasses.replace(replacement, deleted=True)
    replace_ops.save_record(app_ctx.paths.state_dir, replacement)
    return replacement


def _running_tag(
    app_ctx: AppContext, ssh_config: Path, role: Role, default: str, *, reachable: bool
) -> str:
    """Read the image tag a machine runs; ``default`` (images.tag) when it does not say."""
    if reachable:
        try:
            deployed = fink_config_ops.fetch_files(app_ctx.runner, ssh_config, role)
        except CommandError as error:
            raise ValueError(
                f"{role} does not answer ({str(error).splitlines()[0]}): if it is broken, run "
                "the command again with --no-stop"
            ) from error
        if deployed.record is not None:
            return deployed.record.tag
    console.print(f"[yellow]⚠[/] the version {role} runs is unknown: {default} (infra.yaml)")
    return default


def _bring_up_vm(  # noqa: PLR0913 (CLI context, keyword-only)
    app_ctx: AppContext,
    session: infra_ops.InfraSession,
    specs: replace_ops.ServersSpecs,
    ssh_config: Path,
    *,
    before: StackInfo | None,
    record: replace_ops.Replacement,
) -> bool:
    """Create the new VM, check it, deploy the recorded version, start the others (I/O).

    Returns
    -------
    bool
        Whether every machine involved is healthy; the record is then forgotten.
    """
    role, infra = record.role, session.deployment.infra
    console.print(f"[bold]create the new {role} VM[/]")
    final = replace_ops.create_vm(session, specs)
    if final is not None:
        # Forgets the host key of the old VM.
        infra_ops.write_ssh_access(session, before, final)
    console.print("wait for its first boot…")
    try:
        # Any boot identifier will do: the new VM only has to answer over SSH.
        upgrade_ops.wait_for_reboot(app_ctx.runner, ssh_config, role, "", app_ctx.sleep)
    except ValueError as error:
        raise replace_ops.ReplaceError(
            f"the new {role} VM does not answer over SSH (ff-ops vm console {role}); run "
            f"ff-ops vm replace {role} again, which resumes from here"
        ) from error
    if not _run_init(app_ctx, [role]):
        raise replace_ops.ReplaceError(
            f"the new {role} VM is not ready: once fixed, run ff-ops vm replace {role} again, "
            "which resumes from here"
        )
    if not _run_deploy(app_ctx, [role], record.tag, yes=True):
        return False
    others = services_ops.stopped_first(role)
    for other in others:
        console.print(f"[bold]{other}[/]: start the services stopped with {role}")
        app_ctx.runner.run(upgrade_ops.start_command(ssh_config, other, infra))
    context = _deploy_context(app_ctx, session.deployment, ssh_config, record.tag)
    findings = [f for other in others for f in deploy_ops.role_findings(context, other)]
    _print_findings(findings)
    if _any_error(findings):
        return False
    replace_ops.forget_record(app_ctx.paths.state_dir, role)
    console.print(f"[green]✔[/] {role} replaced, running {record.tag}")
    return True


@vm_app.command("start")
def vm_start(ctx: typer.Context, role: RoleArgument) -> None:
    """Start a stopped VM.

    Example: ff-ops vm start compute
    """
    _power(ctx, role, vm_ops.Power.START, yes=True)


# ------------------------------------------------------------------------------ images

ImageTargets = Annotated[
    list[images_ops.ImageTarget] | None,
    typer.Argument(help="Images (default: engine and explorer)."),
]


@images_app.command("list")
def images_list(ctx: typer.Context, targets: ImageTargets = None) -> None:
    """List the tags published on GHCR, newest first (needs `gh` with `read:packages`).

    Example: ff-ops images list engine
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        registry = load_deployment(app_ctx.paths).infra.images.registry
        owner = images_ops.registry_owner(registry)
        for target in targets or list(images_ops.ImageTarget):
            name = images_ops.image_name(registry, target)
            command = images_ops.versions_command(owner, target)
            result = app_ctx.runner.run(command, check=False)
            if images_ops.is_missing_package(result):
                console.print(
                    f"[yellow]⚠[/] {name}: not published yet (CI publishes it after a green "
                    "run on main); if it is private, check that `gh` has read:packages"
                )
                continue
            if not result.ok:
                raise infra_ops.InfraError(
                    f"{result.stderr.strip()}\n  command: {command.display()}\n"
                    "  is `gh` logged in with read:packages? gh auth refresh -s read:packages"
                )
            table = Table(title=name)
            for column in ("tags", "published", "digest"):
                table.add_column(column)
            for version in images_ops.parse_versions(parse_json(result)):
                table.add_row(", ".join(version.tags), version.created_at, version.digest[:19])
            console.print(table)


@images_app.command("build")
def images_build(
    ctx: typer.Context,
    targets: ImageTargets = None,
    push: Annotated[bool, typer.Option(help="Push to GHCR instead of loading locally.")] = False,
    allow_dirty: Annotated[
        bool, typer.Option(help="Build even with uncommitted changes (never with --push).")
    ] = False,
) -> None:
    """Build the images from this machine, tagged sha-<commit> (troubleshooting only).

    CI normally builds and publishes the images once it is green. Pushing from here
    needs `docker login ghcr.io` with a token allowed to write packages, and a clean
    working tree, so that the tag always names the code it contains.

    Example: ff-ops images build engine --push
    """
    app_ctx: AppContext = ctx.obj
    with _fail_nicely():
        registry = load_deployment(app_ctx.paths).infra.images.registry
        images_ops.registry_owner(registry)  # validates the registry before building
        repo = app_ctx.paths.root.parent
        dirty = app_ctx.runner.run(images_ops.dirty_command(repo)).stdout.strip()
        if dirty and (push or not allow_dirty):
            raise infra_ops.InfraError(
                "the working tree has uncommitted changes: commit them first "
                "(--allow-dirty is accepted for local builds only)"
            )
        sha = app_ctx.runner.run(images_ops.head_command(repo)).stdout.strip() or "0" * 40
        tag = images_ops.short_sha_tag(sha)
        selected = targets or list(images_ops.ImageTarget)
        refs = {t: f"{images_ops.image_name(registry, t)}:{tag}" for t in selected}
        verb = "build and push" if push else "build locally"
        if push and not app_ctx.confirm(f"{verb} {', '.join(refs.values())}?"):
            raise infra_ops.InfraError("cancelled")
        for target, ref in refs.items():
            console.print(f"[bold]{verb}[/] {ref}")
            command = images_ops.build_command(repo, target, [ref], push=push)
            if app_ctx.runner.run(command, check=False).returncode:
                raise infra_ops.InfraError(f"the build of {ref} failed (see the log above)")
            console.print(f"[green]✔[/] {ref}")


def main() -> None:
    """Entry point of the ``ff-ops`` script."""
    app()
