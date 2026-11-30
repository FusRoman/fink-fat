"""Changes of the fink-fat configuration (``ff-ops config edit|diff|push|rollback``).

The configuration is ``deploy/config/engine_config.yaml`` (compute and explorer, always the
same file on both) and ``deploy/config/stream.yaml`` (compute). Before a change reaches a
machine it goes through three checks:

1. locally: valid YAML, and the paths the containers rely on (:func:`local_findings`);
2. the *risky* parameters, whose change affects the saved tracking state
   (:func:`risk_findings`);
3. on the compute: ``fink-fat config check`` of the deployed engine image, which loads the
   files with the code of production (:func:`validate_command`).

What a machine runs, and its earlier deployments (``history/``, written by
:func:`finkfat_ops.deploy.archive_script`), are read with one ``ssh`` each, as a tar archive
on standard output. Every function is pure except :func:`fetch_files` and
:func:`fetch_history`.
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import shlex
import tarfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from finkfat_ops import deploy, images
from finkfat_ops.checks import Finding, Level
from finkfat_ops.config import DeployPaths
from finkfat_ops.naming import Role
from finkfat_ops.runner import Command, CommandResult, Runner
from finkfat_ops.ssh import ssh_command

ENGINE_FILE = "config/engine_config.yaml"
"""Bundle path of the engine configuration."""

STREAM_FILE = "config/stream.yaml"
"""Bundle path of the stream configuration."""

CONFIG_ROLES = (Role.COMPUTE, Role.EXPLORER)
"""Machines holding fink-fat configuration, in deployment order."""

REQUIRED_VALUES = {
    (ENGINE_FILE, "storage_path"): "/data/storage",
    (STREAM_FILE, "engine_config"): "/config/engine_config.yaml",
}
"""Values set by the compose files' mounts: anything else loses the state or the file."""

VALIDATION_TIMEOUT_S = 300.0
"""Longest validation on the compute (it may pull the engine image first)."""

WAIT_EDITORS = frozenset({"code", "code-insiders", "codium", "subl"})
"""Graphical editors that only wait for the file to be closed when given ``--wait``."""

UNKNOWN_SUBCOMMAND = "unrecognized subcommand"
"""What ``fink-fat`` answers when its version has no ``config check``."""


class ConfigFile(StrEnum):
    """Configuration files, as named on the command line."""

    ENGINE = "engine"
    STREAM = "stream"

    @property
    def bundle_path(self) -> str:
        """Path of the file in a bundle."""
        return ENGINE_FILE if self is ConfigFile.ENGINE else STREAM_FILE

    def local_path(self, paths: DeployPaths) -> Path:
        """Return the location of the file in ``deploy/``."""
        return paths.root / self.bundle_path


# ------------------------------------------------------------------------- local files


def local_config(paths: DeployPaths) -> dict[str, bytes]:
    """Read the configuration files of ``deploy/config``, by bundle path (reads files).

    Raises
    ------
    ValueError
        A file is missing.
    """
    return deploy.read_files({file.bundle_path: file.local_path(paths) for file in ConfigFile})


def role_config(role: Role, files: Mapping[str, bytes]) -> dict[str, bytes]:
    """Select the configuration files a role uses (pure)."""
    used = {Role.COMPUTE: (ENGINE_FILE, STREAM_FILE), Role.EXPLORER: (ENGINE_FILE,)}
    return {name: files[name] for name in used.get(role, ()) if name in files}


def editor_command(path: Path, environ: Mapping[str, str], editor: str | None = None) -> Command:
    """Open a file in an editor and wait until it is closed (pure).

    Parameters
    ----------
    path : Path
        File to edit.
    environ : Mapping[str, str]
        Environment, for the default editor: ``$VISUAL``, ``$EDITOR``, else ``vi``.
    editor : str | None
        Editor asked for, with its arguments if any. The editors of :data:`WAIT_EDITORS`
        get ``--wait``: they otherwise return at once, before anything is edited.

    Raises
    ------
    ValueError
        The editor is blank or its quotes are unbalanced.
    """
    default = environ.get("VISUAL") or environ.get("EDITOR") or "vi"
    argv = shlex.split(default if editor is None else editor)
    if not argv:
        raise ValueError("the editor is blank")
    if Path(argv[0]).name in WAIT_EDITORS and not {"--wait", "-w"} & set(argv):
        argv.append("--wait")
    return Command(argv=(*argv, str(path)), timeout_s=None, interactive=True)


def parse_yaml(content: bytes) -> dict[str, Any] | None:
    """Parse a configuration file (pure); ``None`` if it is not a YAML mapping."""
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError:
        return None
    return data if isinstance(data, dict) else None


def local_findings(files: Mapping[str, bytes]) -> list[Finding]:
    """Check files without any machine: YAML syntax, and :data:`REQUIRED_VALUES` (pure)."""
    findings = []
    for name, content in sorted(files.items()):
        data = parse_yaml(content)
        if data is None:
            findings.append(Finding(Level.ERROR, f"{name} is not a valid YAML mapping"))
            continue
        findings += [
            Finding(
                Level.ERROR,
                f"{name}: {key} is {data.get(key)!r}, the containers need {value!r}",
            )
            for (file, key), value in REQUIRED_VALUES.items()
            if file == name and data.get(key) != value
        ]
    return findings


# ------------------------------------------------------------------------------- risks


@dataclass(frozen=True)
class Risk:
    """Parameters whose change affects more than the alerts to come.

    Attributes
    ----------
    file : str
        Bundle path of the file holding them.
    keys : tuple[str, ...]
        Dotted keys; each covers everything below it.
    consequence : str
        What changing them does to a running instance.
    """

    file: str
    keys: tuple[str, ...]
    consequence: str


RISKS = (
    Risk(
        ENGINE_FILE,
        ("kalman_shared_context",),
        "the saved states were propagated with the previous dynamical model",
    ),
    Risk(
        ENGINE_FILE,
        ("kfbank_config.slope_parameter_g",),
        "the absolute magnitudes saved with the live lineages used the previous value",
    ),
    Risk(
        ENGINE_FILE,
        (
            "kfbank_config.cap_schedule",
            "kfbank_config.weight_floor",
            "kfbank_config.min_hypotheses",
            "kfbank_config.merge_position_au",
            "kfbank_config.likelihood_window",
        ),
        "applies to every live lineage: hypotheses it prunes cannot be recovered",
    ),
    Risk(
        ENGINE_FILE,
        (
            "advance_params.max_lineage_lifetime_nights",
            "advance_params.stale_llr_floor",
            "advance_params.hard_stale_nights",
            "advance_params.archive_min_real_updates",
            "advance_params.branch_cap",
            "advance_params.n_scan",
        ),
        "applies to every live lineage: branches it purges or prunes cannot be recovered",
    ),
    Risk(
        STREAM_FILE,
        ("source.group_id", "source.topics", "source.bootstrap_servers"),
        "the Kafka offsets reached so far no longer apply: the stream restarts from the oldest "
        "alert retained, and alerts of nights already closed are dropped",
    ),
    Risk(STREAM_FILE, ("source.kind",), "the stream no longer reads the same source"),
    Risk(
        STREAM_FILE,
        ("ingest",),
        "the open night is replayed from its journal with the new ingestion settings",
    ),
    Risk(
        STREAM_FILE,
        ("clock",),
        "the open night may close at once, and a closed night never reopens",
    ),
    Risk(STREAM_FILE, ("database",), "changes whether or how Postgres is fed"),
)
"""Risky parameters. The binning ones (``healpix_depth``, ``time_binner_width``) are not: the
bins are rebuilt every night and never saved."""


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys; lists and empty mappings are values (pure)."""
    if not isinstance(data, dict) or not data:
        return {prefix: data}
    flat: dict[str, Any] = {}
    for key, value in data.items():
        flat |= flatten(value, f"{prefix}.{key}" if prefix else str(key))
    return flat


def changed_keys(before: bytes, after: bytes) -> list[str]:
    """List the dotted keys whose value differs between two YAML files (pure).

    An unreadable file counts as empty, so every key of the other one is listed.
    """
    old, new = (flatten(parse_yaml(content) or {}) for content in (before, after))
    absent = object()
    keys = (old.keys() | new.keys()) - {""}
    return sorted(key for key in keys if old.get(key, absent) != new.get(key, absent))


def risk_findings(before: Mapping[str, bytes], after: Mapping[str, bytes]) -> list[Finding]:
    """Warn about every risky parameter changed between two configurations (pure).

    A file absent from ``before`` (first deployment) has nothing to be compared with, hence
    no warning.
    """
    findings = []
    for risk in RISKS:
        if risk.file not in before or risk.file not in after:
            continue
        touched = [
            key
            for key in changed_keys(before[risk.file], after[risk.file])
            if any(key == top or key.startswith(f"{top}.") for top in risk.keys)
            # A whole section added or removed is listed under its own (parent) key.
            or any(top.startswith(f"{key}.") for top in risk.keys)
        ]
        if touched:
            findings.append(
                Finding(Level.WARN, f"risky change of {', '.join(touched)}", risk.consequence)
            )
    return findings


def unified_diff(before: Mapping[str, bytes], after: Mapping[str, bytes], label: str) -> list[str]:
    """Diff two sets of files, from ``before`` (deployed on ``label``) to ``after`` (pure)."""
    lines: list[str] = []
    for name in sorted(before.keys() | after.keys()):
        old, new = (files.get(name, b"").decode(errors="replace") for files in (before, after))
        lines += difflib.unified_diff(
            old.splitlines(), new.splitlines(), f"{label}:{name}", name, lineterm=""
        )
    return lines


# ------------------------------------------------------------------------ remote files


def fetch_command(config: Path, role: Role, directory: str = deploy.REMOTE_DIR) -> Command:
    """Print the files of a bundle directory as a base64 ``.tar.gz``, without its ``.env`` (pure).

    Nothing is printed when the directory does not exist (a machine never deployed).
    """
    script = (
        f"cd {shlex.quote(directory)} 2>/dev/null || exit 0; "
        f"tar -czf - $(ls -d {deploy.ARCHIVED_FILES} {deploy.ATTEMPT_FILE} 2>/dev/null) "
        "2>/dev/null | base64"
    )
    return ssh_command(config, role, (script,), timeout_s=120.0)


def history_command(config: Path, role: Role) -> Command:
    """Print every earlier deployment of a machine as one base64 ``.tar.gz`` (pure)."""
    script = (
        f"cd {deploy.REMOTE_DIR}/{deploy.HISTORY_DIR} 2>/dev/null || exit 0; tar -czf - . | base64"
    )
    return ssh_command(config, role, (script,), timeout_s=120.0)


def unpack(text: str) -> dict[str, bytes]:
    """Read a base64 ``.tar.gz`` in memory, regular files only (pure).

    Raises
    ------
    ValueError
        The archive is unreadable (a truncated transfer must not look like "no file").
    """
    if not text.strip():
        return {}
    files: dict[str, bytes] = {}
    try:
        data = io.BytesIO(base64.b64decode(text))
        with tarfile.open(fileobj=data, mode="r:gz") as archive:
            for member in archive.getmembers():
                content = archive.extractfile(member) if member.isfile() else None
                if content is not None:
                    files[member.name.removeprefix("./")] = content.read()
    except (ValueError, tarfile.TarError, EOFError, OSError) as error:
        raise ValueError(f"unreadable archive received from the machine: {error}") from error
    return files


@dataclass(frozen=True)
class Deployed:
    """A deployment read on a machine: the current one, or one of its history.

    Attributes
    ----------
    files : dict[str, bytes]
        Its files by bundle path, ``deployed.json`` and ``.env`` excluded.
    record : deploy.DeployRecord | None
        Its ``deployed.json``.
    name : str
        Name of the history entry; empty for the current deployment.
    attempt : deploy.DeployRecord | None
        Its ``attempt.json``: what the files in place were meant to run (``None`` for a
        history entry, and when sent by an older ff-ops).
    """

    files: dict[str, bytes]
    record: deploy.DeployRecord | None = None
    name: str = ""
    attempt: deploy.DeployRecord | None = None

    @classmethod
    def of(cls, files: Mapping[str, bytes], name: str = "") -> Deployed:
        """Separate the record and the attempt from the other files (pure)."""
        content = dict(files)
        record, attempt = (
            deploy.parse_deploy_record(content.pop(file, b"").decode(errors="replace"))
            for file in (deploy.RECORD_FILE, deploy.ATTEMPT_FILE)
        )
        return cls(content, record, name, attempt)

    @property
    def tag(self) -> str | None:
        """Image tag of the files in place (even if their deployment failed)."""
        known = self.attempt or self.record
        return known.tag if known else None

    @property
    def complete(self) -> bool:
        """Whether the files are those of the last successful deployment.

        False after a deployment that failed once its files were sent: the containers may
        not have read them.
        """
        if self.record is None or self.record.config != deploy.config_fingerprint(self.files):
            return False
        return self.attempt is None or self.attempt.same_content(self.record)

    @property
    def config(self) -> dict[str, bytes]:
        """Its fink-fat configuration files."""
        return {n: c for n, c in self.files.items() if n in (ENGINE_FILE, STREAM_FILE)}


def parse_history(files: Mapping[str, bytes]) -> list[Deployed]:
    """Group the files of :func:`history_command` by entry, newest first (pure)."""
    entries: dict[str, dict[str, bytes]] = {}
    for path, content in files.items():
        entry, _, name = path.partition("/")
        if name and not entry.endswith(deploy.PARTIAL_SUFFIX):
            entries.setdefault(entry, {})[name] = content
    # Entries are named after their UTC date: the alphabetical order is chronological.
    return [Deployed.of(entries[name], name) for name in sorted(entries, reverse=True)]


def fetch_files(runner: Runner, config: Path, role: Role) -> Deployed:
    """Read what a machine runs (one ``ssh`` call)."""
    return Deployed.of(unpack(runner.run(fetch_command(config, role)).stdout))


def fetch_history(runner: Runner, config: Path, role: Role) -> list[Deployed]:
    """Read a machine's earlier deployments, newest first (one ``ssh`` call)."""
    return parse_history(unpack(runner.run(history_command(config, role)).stdout))


def config_changes(before: Mapping[str, bytes], after: Mapping[str, bytes]) -> list[str]:
    """List the parameters that differ between two configurations, as ``file: key`` (pure).

    A file changed without any parameter (comments, layout) is listed on its own.
    """
    changes = []
    for file in ConfigFile:
        old, new = (files.get(file.bundle_path, b"") for files in (before, after))
        if old != new:
            keys = changed_keys(old, new)
            changes += [f"{file}: {key}" for key in keys] or [f"{file}: comments only"]
    return changes


def find_entry(entries: Sequence[Deployed], name: str) -> Deployed:
    """Return the history entry called ``name`` (pure).

    Raises
    ------
    ValueError
        No such entry.
    """
    for entry in entries:
        if entry.name == name:
            return entry
    names = ", ".join(entry.name for entry in entries) or "none"
    raise ValueError(f"no deployment {name} in the history (available: {names})")


def rollback_target(
    history: Sequence[Deployed], current: Mapping[str, bytes], name: str | None
) -> Deployed:
    """Choose the deployment whose configuration is restored (pure).

    Parameters
    ----------
    history : Sequence[Deployed]
        Earlier deployments of the compute, newest first.
    current : Mapping[str, bytes]
        Configuration files it runs.
    name : str | None
        Entry asked for; ``None`` for the newest one whose configuration differs.

    Raises
    ------
    ValueError
        No such entry, or no different configuration to go back to.
    """
    candidates = [entry for entry in history if set(entry.config) == {ENGINE_FILE, STREAM_FILE}]
    if name is not None:
        return find_entry(candidates, name)
    for entry in candidates:
        if entry.config != dict(current):
            return entry
    names = ", ".join(entry.name for entry in candidates) or "none"
    raise ValueError(f"no earlier, different configuration to go back to (history: {names})")


def changed_roles(
    wanted: Mapping[str, bytes], deployed: Mapping[Role, Deployed], roles: Iterable[Role]
) -> list[Role]:
    """List the machines to redeploy to run the configuration ``wanted`` (pure).

    Those whose files differ, and those whose last deployment did not succeed.
    """
    return [
        role
        for role in roles
        if role in deployed
        and (not deployed[role].complete or deployed[role].config != role_config(role, wanted))
    ]


# -------------------------------------------------------------------------- validation


def validate_command(config: Path, registry: str, tag: str, files: Mapping[str, bytes]) -> Command:
    """Validate files on the compute with the engine image ``tag`` (pure).

    The files travel on stdin into a temporary directory, removed afterwards whatever
    happens. The container has no network and no secret.
    """
    image = shlex.quote(f"{images.image_name(registry, images.ImageTarget.ENGINE)}:{tag}")
    arguments = []
    if ENGINE_FILE in files:
        arguments += ["--engine", f"/{ENGINE_FILE}"]
    if STREAM_FILE in files:
        arguments += ["--stream", f"/{STREAM_FILE}"]
    script = (
        # 755: mktemp gives 700, unreadable by the image's unprivileged user.
        'd=$(mktemp -d) && trap \'rm -rf "$d"\' EXIT && chmod 755 "$d" && '
        'base64 -d | tar -xzf - --no-same-owner -C "$d" && '
        f'docker run --rm --network none -v "$d/config:/config:ro" {image} '
        f"config check --json {shlex.join(arguments)}"
    )
    command = ssh_command(config, Role.COMPUTE, (script,), timeout_s=VALIDATION_TIMEOUT_S)
    return replace(command, stdin=deploy.pack_files(files))


def validation_findings(tag: str, result: CommandResult) -> list[Finding]:
    """Turn the result of :func:`validate_command` into findings (pure).

    Returns
    -------
    list[Finding]
        The verdict, then a warning when engine parameters are absent from the file: they
        take the default of that version, which may not be the value wanted.
    """
    if UNKNOWN_SUBCOMMAND in result.stderr:
        return [
            Finding(
                Level.WARN,
                f"fink-fat {tag} has no `config check`: the configuration is not validated",
                "deploy a release that has it, then push again",
            )
        ]
    reports = parse_reports(result.stdout)
    if not result.ok:
        # Without a report, docker or ssh failed before fink-fat could answer.
        errors = [f"{report['path']}: {report['error']}" for report in reports if report["error"]]
        detail = "\n".join(errors) or (result.stderr or result.stdout).strip()
        verdict = "refuses" if errors else "could not check"
        return [
            Finding(
                Level.ERROR,
                f"fink-fat {tag} {verdict} the configuration:\n"
                f"{detail or f'exit status {result.returncode}'}",
            )
        ]
    findings = [Finding(Level.OK, f"fink-fat {tag} accepts the configuration")]
    for report in reports:
        defaults = report["defaults"]
        if defaults:
            values = (f"{key} = {json.dumps(value)}" for key, value in sorted(defaults.items()))
            findings.append(
                Finding(
                    Level.WARN,
                    f"{len(defaults)} parameter(s) absent from {Path(report['path']).name}, "
                    "default used",
                    "\n      ".join(values),
                )
            )
    return findings


def parse_reports(text: str) -> list[dict[str, Any]]:
    """Read the ``files`` of ``fink-fat config check --json`` (pure); empty if unreadable."""
    try:
        files = json.loads(text)["files"]
        return [
            {"path": str(f["path"]), "error": f["error"], "defaults": dict(f["defaults"])}
            for f in files
        ]
    except (ValueError, KeyError, TypeError):
        return []
