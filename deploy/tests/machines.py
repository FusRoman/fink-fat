"""Fake machines, deployed from the files of a ``deploy_dir`` (shared by the tests)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from finkfat_ops.cli import AppContext, app
from finkfat_ops.config import DeployPaths, load_deployment
from finkfat_ops.deploy import build_bundle, deploy_record, pack_files, read_files, static_files
from finkfat_ops.fink_config import (
    ENGINE_FILE,
    STREAM_FILE,
    fetch_command,
    history_command,
    local_config,
    unpack,
    validate_command,
)
from finkfat_ops.naming import Role
from finkfat_ops.runner import CommandResult, FakeRunner

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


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

    def fail(self, role: Role, tag: str) -> None:
        """Leave the files of a deployment of ``tag`` that failed once they were sent."""
        record = json.loads(self.files[role]["deployed.json"])
        attempt = {"tag": tag, "config": record["config"], "operation": "failed"}
        self.files[role]["attempt.json"] = json.dumps(attempt).encode()

    def ssh(self, role: Role, *script: str) -> list[str]:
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
        """Run ``ff-ops config <args>``."""
        return self.ff_ops(runner, "config", *args, accept=accept)

    def ff_ops(self, runner: FakeRunner, *args: str, accept: bool = True):
        """Run ``ff-ops <args>``."""
        context = AppContext(paths=DeployPaths(self.dir), runner=runner, confirm=lambda _: accept)
        return CliRunner().invoke(app, list(args), obj=context)

    def change(self, old: str, new: str, name: str = ENGINE_FILE) -> None:
        path = self.dir / name
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")


def uploads(runner: FakeRunner) -> dict[str, dict[str, bytes]]:
    return {c.argv[7]: unpack(c.stdin or "") for c in runner.calls if "tar -xzpf" in c.argv[-1]}
