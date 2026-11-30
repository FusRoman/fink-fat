"""Tests of finkfat_ops.fink_config and of the ``ff-ops config`` commands built on it."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from finkfat_ops.checks import Level
from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.deploy import (
    HISTORY_LENGTH,
    archive_script,
    build_bundle,
    content_env,
    deploy_record,
    health_checks,
    pack_files,
    read_files,
    static_files,
)
from finkfat_ops.fink_config import (
    ENGINE_FILE,
    RISKS,
    STREAM_FILE,
    Deployed,
    changed_keys,
    changed_roles,
    config_changes,
    editor_command,
    fetch_command,
    flatten,
    history_command,
    local_config,
    local_findings,
    parse_history,
    parse_yaml,
    risk_findings,
    rollback_target,
    unified_diff,
    unpack,
    validate_command,
    validation_findings,
)
from finkfat_ops.naming import Role
from finkfat_ops.runner import CommandResult, FakeRunner

CONFIG = Path("/d/.state/ssh_config")
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


# ------------------------------------------------------------------------- local files


def test_the_versioned_configuration_passes_the_local_checks(deploy_dir: Path) -> None:
    files = local_config(DeployPaths(deploy_dir))
    assert set(files) == {ENGINE_FILE, STREAM_FILE}
    assert local_findings(files) == []


def test_local_checks_refuse_bad_yaml_and_moved_paths() -> None:
    (bad,) = local_findings({ENGINE_FILE: b"a: [1"})
    assert bad.level == Level.ERROR and "not a valid YAML" in bad.message
    (moved,) = local_findings({ENGINE_FILE: b"storage_path: ./storage"})
    assert moved.level == Level.ERROR and "/data/storage" in moved.message
    (stream,) = local_findings({STREAM_FILE: b"engine_config: other.yaml"})
    assert "/config/engine_config.yaml" in stream.message


def test_editor_is_split_and_interactive() -> None:
    command = editor_command(Path("/x/e.yaml"), {"EDITOR": "code --wait"})
    assert command.argv == ("code", "--wait", "/x/e.yaml")
    assert command.interactive and command.timeout_s is None
    assert editor_command(Path("e"), {"VISUAL": "nano", "EDITOR": "vim"}).argv[0] == "nano"
    assert editor_command(Path("e"), {}).argv[0] == "vi"


def test_editor_option_wins_and_graphical_editors_wait() -> None:
    environ = {"EDITOR": "vim"}
    assert editor_command(Path("e"), environ, "code").argv == ("code", "--wait", "e")
    assert editor_command(Path("e"), environ, "/usr/bin/code -n").argv == (
        *("/usr/bin/code", "-n", "--wait"),
        "e",
    )
    assert editor_command(Path("e"), environ, "code -w").argv == ("code", "-w", "e")
    assert editor_command(Path("e"), environ, "nano").argv == ("nano", "e")
    with pytest.raises(ValueError, match="blank"):
        editor_command(Path("e"), environ, " ")


# ------------------------------------------------------------------------------- risks


def test_changed_keys_are_dotted_and_see_null() -> None:
    before = b"a: {b: 1, c: [1, 2]}\nd: null"
    assert changed_keys(before, before) == []
    assert changed_keys(before, b"a: {b: 2, c: [1, 3]}") == ["a.b", "a.c", "d"]
    assert flatten({"a": {}}) == {"a": {}}


def test_risky_parameters_are_named_with_their_consequence(deploy_dir: Path) -> None:
    before = local_config(DeployPaths(deploy_dir))
    engine = before[ENGINE_FILE].replace(b"branch_cap: 10", b"branch_cap: 5")
    engine = engine.replace(b"healpix_depth: 8", b"healpix_depth: 9")  # bins are not saved
    engine = engine.replace(b"n_rho: 50", b"n_rho: 60")  # new lineages only
    assert engine != before[ENGINE_FILE]
    (risk,) = risk_findings(before, {**before, ENGINE_FILE: engine})
    assert risk.level == Level.WARN
    assert risk.message == "risky change of advance_params.branch_cap"
    assert "cannot be recovered" in (risk.fix or "")


def test_a_removed_section_is_risky() -> None:
    (risk,) = risk_findings({STREAM_FILE: b"database: {url: x}"}, {STREAM_FILE: b"a: 1"})
    assert "database" in risk.message
    (empty,) = risk_findings({STREAM_FILE: b"database: {}"}, {STREAM_FILE: b"a: 1"})
    assert "database" in empty.message
    # A scalar standing for the whole section.
    parent, *_ = risk_findings(
        {STREAM_FILE: b"source: {group_id: g}"}, {STREAM_FILE: b"source: {}"}
    )
    assert "source.group_id" in parent.message


def test_risk_keys_exist_in_the_real_files(deploy_dir: Path) -> None:
    files = local_config(DeployPaths(deploy_dir))
    optional = {"clock"}  # defaults used: absent from the production file
    for risk in RISKS:
        keys = flatten(parse_yaml(files[risk.file]))
        for top in set(risk.keys) - optional:
            assert any(k == top or k.startswith(f"{top}.") for k in keys), top


def test_nothing_to_compare_with_is_not_risky() -> None:
    assert risk_findings({}, {ENGINE_FILE: b"kalman_shared_context: 1"}) == []


def test_unified_diff_names_the_machine() -> None:
    lines = unified_diff({ENGINE_FILE: b"a: 1\n"}, {ENGINE_FILE: b"a: 2\n"}, "compute")
    assert lines[:2] == [f"--- compute:{ENGINE_FILE}", f"+++ {ENGINE_FILE}"]
    assert lines[-2:] == ["-a: 1", "+a: 2"]
    assert unified_diff({"x": b"1"}, {"x": b"1"}, "compute") == []


# ------------------------------------------------------- scripts, run in a real shell


def _bash(script: str, stdin: str | None = None) -> str:
    """Run a remote script locally, on temporary directories only."""
    done = subprocess.run(
        ["bash", "-c", script], input=stdin, capture_output=True, text=True, check=True
    )
    return done.stdout


def _bundle_dir(root: Path, config: str, mtime: int) -> None:
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "engine_config.yaml").write_text(config, encoding="utf-8")
    (root / "compose.yml").write_text("c", encoding="utf-8")
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    (root / "deployed.json").write_text("{}", encoding="utf-8")
    os.utime(root / "deployed.json", (mtime, mtime))


def test_archive_keeps_the_running_deployment_without_secrets(tmp_path: Path) -> None:
    script = archive_script(str(tmp_path))
    _bash(script)  # never deployed: nothing to keep
    assert not (tmp_path / "history").exists()
    _bundle_dir(tmp_path, "good", 1_000_000_000)
    _bash(script)
    (entry,) = (tmp_path / "history").iterdir()
    assert entry.name == "20010909T014640Z"
    assert {p.name for p in entry.iterdir()} == {"compose.yml", "config", "deployed.json"}
    assert (tmp_path / "history").stat().st_mode & 0o777 == 0o700
    # A failed deployment replaced the files but not deployed.json: the copy stays the good one.
    (tmp_path / "config" / "engine_config.yaml").write_text("bad", encoding="utf-8")
    _bash(script)
    assert (entry / "config" / "engine_config.yaml").read_text(encoding="utf-8") == "good"


def test_archive_keeps_the_newest_entries(tmp_path: Path) -> None:
    for i in range(HISTORY_LENGTH + 3):
        _bundle_dir(tmp_path, str(i), 1_000_000_000 + i)
        _bash(archive_script(str(tmp_path)))
    names = sorted(p.name for p in (tmp_path / "history").iterdir())
    assert len(names) == HISTORY_LENGTH
    assert names[0] == "20010909T014643Z"


def test_fetch_reads_the_files_but_never_the_env(tmp_path: Path) -> None:
    _bundle_dir(tmp_path, "x", 1_000_000_000)
    _bash(archive_script(str(tmp_path)))
    files = unpack(_bash(fetch_command(CONFIG, Role.COMPUTE, str(tmp_path)).argv[-1]))
    assert set(files) == {"compose.yml", ENGINE_FILE, "deployed.json"}
    missing = fetch_command(CONFIG, Role.COMPUTE, str(tmp_path / "absent"))
    assert unpack(_bash(missing.argv[-1])) == {}
    script = history_command(CONFIG, Role.COMPUTE).argv[-1].replace("/opt/finkfat", str(tmp_path))
    (entry,) = parse_history(unpack(_bash(script)))
    assert entry.name == "20010909T014640Z" and entry.config == {ENGINE_FILE: b"x"}


def test_validation_script_mounts_the_files_and_cleans_up(tmp_path: Path) -> None:
    files = {ENGINE_FILE: b"e", STREAM_FILE: b"s"}
    command = validate_command(CONFIG, "ghcr.io/o", "v1.1.0", files)
    fake = tmp_path / "docker"
    fake.write_text(
        '#!/bin/sh\nfor a in "$@"; do case $a in *:/config:ro) d=${a%:/config:ro};; esac; done\n'
        'echo "$@"; cat "$d/engine_config.yaml" "$d/stream.yaml"\nexit 3\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "TMPDIR": str(tmp_path / "t")}
    (tmp_path / "t").mkdir()
    done = subprocess.run(
        ["bash", "-c", command.argv[-1]],
        input=command.stdin,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 3  # the exit status of docker, through the cleanup
    assert done.stdout.endswith("es")
    assert "ghcr.io/o/fink-fat-engine:v1.1.0 config check --json" in done.stdout
    assert f"--engine /{ENGINE_FILE} --stream /{STREAM_FILE}" in done.stdout
    assert list((tmp_path / "t").iterdir()) == []


def _report(error: str | None = None, **defaults: object) -> str:
    entry = {"path": f"/{ENGINE_FILE}", "valid": not error, "error": error, "defaults": defaults}
    return json.dumps({"files": [entry]})


def test_validation_outcomes() -> None:
    (accepted,) = validation_findings("v1", CommandResult(stdout=_report()))
    assert accepted.level == Level.OK
    old = CommandResult(returncode=2, stderr="error: unrecognized subcommand 'config'")
    (unchecked,) = validation_findings("v1", old)
    assert unchecked.level == Level.WARN
    (bad,) = validation_findings("v1", CommandResult(returncode=1, stdout=_report("x: [boom]")))
    assert bad.level == Level.ERROR and "refuses" in bad.message and "[boom]" in bad.message
    (broken,) = validation_findings("v1", CommandResult(returncode=125, stderr="no such image"))
    assert broken.level == Level.ERROR and "could not check" in broken.message
    assert "no such image" in broken.message


def test_defaulted_parameters_are_a_warning() -> None:
    text = _report(**{"b.c": 3, "a": None})
    accepted, warning = validation_findings("v1", CommandResult(stdout=text))
    assert accepted.level == Level.OK and warning.level == Level.WARN
    assert warning.message == "2 parameter(s) absent from engine_config.yaml, default used"
    assert (warning.fix or "").split("\n      ") == ["a = null", "b.c = 3"]


def test_a_truncated_archive_is_an_error() -> None:
    archive = pack_files({"a": b"x" * 5000})
    assert unpack(archive) == {"a": b"x" * 5000}
    with pytest.raises(ValueError, match="unreadable archive"):
        unpack(archive[: len(archive) // 2])


# ---------------------------------------------------------------------------- rollback


def _entry(name: str, engine: bytes, stream: bytes = b"s") -> Deployed:
    return Deployed({ENGINE_FILE: engine, STREAM_FILE: stream}, name=name)


def test_rollback_goes_to_the_newest_different_configuration() -> None:
    history = [_entry("3", b"now"), _entry("2", b"old"), _entry("1", b"older")]
    current = {ENGINE_FILE: b"now", STREAM_FILE: b"s"}
    assert rollback_target(history, current, None).name == "2"
    assert rollback_target(history, current, "1").name == "1"
    with pytest.raises(ValueError, match="available: 3, 2, 1"):
        rollback_target(history, current, "9")
    with pytest.raises(ValueError, match="no earlier"):
        rollback_target(history[:1], current, None)


def test_history_ignores_partial_entries() -> None:
    files = {"2/config/engine_config.yaml": b"b", "1/compose.yml": b"a", "3.tmp/compose.yml": b"c"}
    assert [entry.name for entry in parse_history(files)] == ["2", "1"]


# -------------------------------------------------------------------- content labels


def test_content_env_follows_the_mounted_files_only() -> None:
    base = {"compose.yml": b"c", ENGINE_FILE: b"e", "Caddyfile": b"k"}
    env = content_env(base)
    assert set(env) == {"FFAT_CONFIG", "FFAT_CADDYFILE"}
    assert content_env({**base, "compose.yml": b"other"}) == env
    changed = content_env({**base, ENGINE_FILE: b"f"})
    assert changed["FFAT_CONFIG"] != env["FFAT_CONFIG"]
    assert changed["FFAT_CADDYFILE"] == env["FFAT_CADDYFILE"]
    assert content_env({"compose.yml": b"c"}) == {}


# ------------------------------------------------------------------------ the commands


class Machines:
    """A compute and an explorer, deployed from the files of ``deploy_dir``."""

    def __init__(self, deploy_dir: Path, tag: str = "v0.9.0") -> None:
        self.dir = deploy_dir
        (deploy_dir / ".state").mkdir()
        self.config = deploy_dir / ".state" / "ssh_config"
        self.config.write_text("Host x\n", encoding="utf-8")
        paths = DeployPaths(deploy_dir)
        self.files = {}
        for role in (Role.COMPUTE, Role.EXPLORER):
            bundle = build_bundle(
                role, load_deployment(paths), tag, read_files(static_files(role, paths))
            )
            self.files[role] = {
                **bundle.files,
                "deployed.json": deploy_record(bundle, NOW).encode(),
            }

    def _ssh(self, role: Role, *script: str) -> list[str]:
        return [
            *["ssh", "-F", str(self.config), "-o", "BatchMode=yes", "-o", "LogLevel=ERROR"],
            f"ffat-{role}",
            *script,
        ]

    def runner(
        self, *, validation: CommandResult | None = None, history: dict[str, bytes] | None = None
    ) -> FakeRunner:
        runner = FakeRunner()
        files = local_config(DeployPaths(self.dir))
        for role, found in self.files.items():
            fetch = fetch_command(self.config, role).argv
            runner.on(fetch, CommandResult(stdout=pack_files(found)))
        if history is not None:
            archive = pack_files(history)
            files = {n.partition("/")[2]: c for n, c in history.items()}
            runner.on(
                history_command(self.config, Role.COMPUTE).argv, CommandResult(stdout=archive)
            )
        check = validate_command(
            self.config,
            load_deployment(DeployPaths(self.dir)).infra.images.registry,
            "v0.9.0",
            {n: files[n] for n in (ENGINE_FILE, STREAM_FILE)},
        )
        runner.on(check.argv, validation or CommandResult())
        return (
            runner.on(["ssh"], CommandResult())
            .on(["curl"], CommandResult())
            .on(["true"], CommandResult())
        )

    def run(self, runner: FakeRunner, *args: str, accept: bool = True):
        context = AppContext(paths=DeployPaths(self.dir), runner=runner, confirm=lambda _: accept)
        return CliRunner().invoke(app, ["config", *args], obj=context)

    def change(self, old: str, new: str, name: str = ENGINE_FILE) -> None:
        path = self.dir / name
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")


def _uploads(runner: FakeRunner) -> dict[str, dict[str, bytes]]:
    return {c.argv[7]: unpack(c.stdin or "") for c in runner.calls if "tar -xzpf" in c.argv[-1]}


def test_diff_without_change(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    result = machines.run(machines.runner(), "diff")
    assert result.exit_code == 0, result.output
    assert "have the configuration of deploy/" in result.output


def test_push_without_change_sends_nothing(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = machines.runner()
    result = machines.run(runner, "push")
    assert result.exit_code == 0, result.output
    assert len(runner.calls) == 2  # the two reads


def test_push_of_the_engine_file_reaches_both_machines_with_their_tag(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    runner = machines.runner()
    result = machines.run(runner, "push")
    assert result.exit_code == 0, result.output
    assert "+  branch_cap: 5" in result.output
    assert "risky change of advance_params.branch_cap" in result.output
    uploads = _uploads(runner)
    assert list(uploads) == ["ffat-compute", "ffat-explorer"]
    for files in uploads.values():
        assert b"branch_cap: 5" in files[ENGINE_FILE]
        assert b"FFAT_TAG='v0.9.0'" in files[".env"]  # not images.tag


def test_push_of_the_stream_file_only_touches_the_compute(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change('"3 min"', '"4 min"', STREAM_FILE)
    runner = machines.runner()
    assert machines.run(runner, "push").exit_code == 0
    assert list(_uploads(runner)) == ["ffat-compute"]


def test_push_refused_by_fink_fat_or_the_operator_sends_nothing(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: -1")
    runner = machines.runner(validation=CommandResult(returncode=1, stderr="must be positive"))
    result = machines.run(runner, "push")
    assert result.exit_code == 1 and "must be positive" in result.output
    assert _uploads(runner) == {}
    runner = machines.runner()
    assert machines.run(runner, "push", accept=False).exit_code == 1
    assert _uploads(runner) == {}


def test_push_with_an_image_that_cannot_validate_only_warns(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    old = CommandResult(returncode=2, stderr="error: unrecognized subcommand 'config'")
    result = machines.run(machines.runner(validation=old), "push")
    assert result.exit_code == 0, result.output
    assert "is not validated" in result.output


def test_push_refuses_a_moved_storage_path_without_asking_the_compute(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("storage_path: /data/storage", "storage_path: /data/other")
    runner = machines.runner()
    result = machines.run(runner, "push")
    assert result.exit_code == 1 and "/data/storage" in result.output
    assert not any("docker run" in call.argv[-1] for call in runner.calls)


def test_push_completes_a_deployment_that_failed_midway(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    # The new files reached the compute, but its containers never restarted.
    machines.files[Role.COMPUTE][ENGINE_FILE] = (deploy_dir / ENGINE_FILE).read_bytes()
    runner = machines.runner()
    assert machines.run(runner, "push").exit_code == 0
    assert list(_uploads(runner)) == ["ffat-compute", "ffat-explorer"]


def test_unhealthy_push_stops_and_points_to_the_rollback(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    (stable,) = health_checks(Role.COMPUTE)
    runner = machines.runner()
    failing = FakeRunner().on(
        machines._ssh(Role.COMPUTE, *stable.command), CommandResult(returncode=1)
    )
    runner.responses[:0] = failing.responses
    result = machines.run(runner, "push")
    assert result.exit_code == 1 and "ff-ops config rollback" in result.output
    assert list(_uploads(runner)) == ["ffat-compute"]


def test_push_on_a_machine_never_deployed_is_refused(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    machines.files[Role.EXPLORER] = {}
    result = machines.run(machines.runner(), "push")
    assert result.exit_code == 1 and "never deployed: explorer" in result.output


def test_rollback_restores_the_machines_and_leaves_deploy_alone(deploy_dir: Path) -> None:
    old = dict(local_config(DeployPaths(deploy_dir)))
    old[ENGINE_FILE] = old[ENGINE_FILE].replace(b"branch_cap: 10", b"branch_cap: 7")
    machines = Machines(deploy_dir)
    history = {f"20260102T030405Z/{name}": content for name, content in old.items()}
    runner = machines.runner(history=history)
    before = (deploy_dir / ENGINE_FILE).read_bytes()
    result = machines.run(runner, "rollback")
    assert result.exit_code == 0, result.output
    assert "20260102T030405Z" in result.output
    uploads = _uploads(runner)
    assert list(uploads) == ["ffat-compute", "ffat-explorer"]
    assert all(b"branch_cap: 7" in files[ENGINE_FILE] for files in uploads.values())
    assert (deploy_dir / ENGINE_FILE).read_bytes() == before
    assert "differs from what now runs" in result.output


def test_config_changes_name_the_file_and_the_parameter() -> None:
    before = {ENGINE_FILE: b"a: 1", STREAM_FILE: b"b: 1"}
    assert config_changes(before, before) == []
    after = {ENGINE_FILE: b"a: 2", STREAM_FILE: b"b: 1  # why"}
    assert config_changes(before, after) == ["engine: a", "stream: comments only"]


def _older(deploy_dir: Path) -> dict[str, bytes]:
    files = local_config(DeployPaths(deploy_dir))
    files[ENGINE_FILE] = files[ENGINE_FILE].replace(b"branch_cap: 10", b"branch_cap: 7")
    record = b'{"tag": "v0.8.0", "config": "x", "deployed_at": "2026-01-01T00:00:00+00:00"}'
    return {f"20260101T000000Z/{n}": c for n, c in {**files, "deployed.json": record}.items()}


def test_history_lists_the_deployments_and_what_they_changed(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    result = machines.run(machines.runner(history=_older(deploy_dir)), "history")
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert text.index("running") < text.index("20260101T000000Z")
    assert "v0.9.0" in text and "v0.8.0" in text
    assert "(oldest kept)" in text and "branch_cap" in text


def test_history_of_one_entry_shows_its_diff(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    runner = machines.runner(history=_older(deploy_dir))
    result = machines.run(runner, "history", "20260101T000000Z")
    assert result.exit_code == 0, result.output
    assert "-  branch_cap: 7" in result.output and "+  branch_cap: 10" in result.output
    unknown = machines.run(machines.runner(history=_older(deploy_dir)), "history", "nope")
    assert unknown.exit_code == 1 and "available: 20260101T000000Z" in unknown.output


def test_rollback_without_history_says_so(deploy_dir: Path) -> None:
    machines = Machines(deploy_dir)
    result = machines.run(machines.runner(), "rollback")
    assert result.exit_code == 1 and "no earlier" in result.output


def test_edit_opens_the_editor_and_never_sends(
    deploy_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.setenv("EDITOR", "true")
    machines = Machines(deploy_dir)
    machines.change("branch_cap: 10", "branch_cap: 5")
    runner = machines.runner()
    result = machines.run(runner, "edit", "engine")
    assert result.exit_code == 0, result.output
    assert runner.calls[0].argv == ("true", str(deploy_dir / ENGINE_FILE))
    assert "next: ff-ops config push" in result.output
    assert _uploads(runner) == {}


def test_edit_with_another_editor(deploy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDITOR", "true")
    machines = Machines(deploy_dir)
    runner = machines.runner().on(["code"], CommandResult())
    result = machines.run(runner, "edit", "stream", "-e", "code")
    assert result.exit_code == 0, result.output
    assert runner.calls[0].argv == ("code", "--wait", str(deploy_dir / STREAM_FILE))


def test_changed_roles_ignores_absent_machines() -> None:
    assert changed_roles({ENGINE_FILE: b"e"}, {}, [Role.COMPUTE]) == []
