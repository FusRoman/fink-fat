"""Cinder volume commands and the parsing of their results.

All functions are pure: they build :class:`~finkfat_ops.runner.Command` values or
interpret JSON already returned by ``openstack``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from finkfat_ops.heat.storage import DataVolume
from finkfat_ops.naming import Role, premigrate_prefix
from finkfat_ops.openstack import OpenStackCli
from finkfat_ops.runner import Command


@dataclass(frozen=True)
class VolumeInfo:
    """A Cinder volume as listed by ``openstack volume list``.

    Attributes
    ----------
    id : str
        Volume ID.
    name : str
        Volume name.
    status : str
        Cinder status, e.g. ``available`` or ``in-use``.
    size_gb : int
        Current size.
    attached_to : str
        Cinder's description of the attachment (empty when detached).
    """

    id: str
    name: str
    status: str
    size_gb: int
    attached_to: str = ""


def list_by_name_command(cli: OpenStackCli, name: str) -> Command:
    """``openstack volume list --name <name>`` (every volume carrying that exact name)."""
    return cli.command("volume", "list", "--name", name)


def parse_volume_list(data: Any) -> list[VolumeInfo]:
    """Build :class:`VolumeInfo` values from ``openstack volume list -f json``.

    Parameters
    ----------
    data : Any
        Decoded JSON output (a list of objects with ``ID``, ``Name``, ``Status``,
        ``Size`` and ``Attached to``); ``None`` (dry-run) gives an empty list.

    Returns
    -------
    list[VolumeInfo]
        The volumes, in the order listed.
    """
    return [
        VolumeInfo(
            id=item["ID"],
            name=item.get("Name") or "",
            status=item.get("Status") or "",
            size_gb=int(item.get("Size") or 0),
            attached_to=describe_attachments(item.get("Attached to")),
        )
        for item in data or []
    ]


SNAPSHOT_API_VERSION = "3.66"
"""Block storage API version from which a volume in use can be snapshotted without ``force``.

It has to be asked for: left to itself, the client drops ``--force`` as soon as the server
knows 3.66, but may send its request with an older version, in which ``force`` is required.
"""


def describe_attachments(value: Any) -> str:
    """Write the ``Attached to`` column of ``openstack volume list -f json``.

    A list of attachments, or a text already written by the client (its version decides).
    """
    if isinstance(value, list):
        return ", ".join(
            f"{item.get('server_id', '?')} on {item.get('device', '?')}"
            for item in value
            if isinstance(item, dict)
        )
    return str(value or "").strip()


def snapshot_name(volume: DataVolume, when: datetime) -> str:
    """Return a snapshot name, e.g. ``ffat-prod-vol-pgdata-20261124T093000Z``.

    Parameters
    ----------
    volume : DataVolume
        The snapshotted data volume.
    when : datetime
        Time of the snapshot, in UTC.
    """
    return f"{volume.name}-{when:%Y%m%dT%H%M%SZ}"


def snapshot_command(
    cli: OpenStackCli,
    volume_id: str,
    name: str,
    description: str = "taken by ff-ops volume snapshot",
    properties: Mapping[str, str] | None = None,
) -> Command:
    """``openstack volume snapshot create``, of a volume that may be in use.

    The result is then crash-consistent, which Postgres recovers from (its WAL lives on the
    same volume). It takes :data:`SNAPSHOT_API_VERSION`.

    Parameters
    ----------
    cli : OpenStackCli
        Command builder.
    volume_id : str
        Volume to snapshot.
    name : str
        Snapshot name (see :func:`snapshot_name`).
    description : str
        Why it was taken.
    properties : Mapping[str, str] | None
        Metadata to record with it.
    """
    metadata = []
    for key, value in sorted((properties or {}).items()):
        metadata += ["--property", f"{key}={value}"]
    return cli.command(
        "--os-volume-api-version",
        SNAPSHOT_API_VERSION,
        "volume",
        "snapshot",
        "create",
        "--volume",
        volume_id,
        "--description",
        description,
        *metadata,
        name,
    )


def snapshot_show_command(
    cli: OpenStackCli, name_or_id: str, *, json_output: bool = False
) -> Command:
    """``openstack volume snapshot show <name or ID>`` (status of a snapshot)."""
    return cli.command("volume", "snapshot", "show", name_or_id, json_output=json_output)


# -------------------------------------------------------------------------- snapshots

KEPT_SNAPSHOTS = 3
"""Pre-migration snapshots of a machine that are never proposed for deletion."""


@dataclass(frozen=True)
class SnapshotInfo:
    """A Cinder snapshot of a data volume.

    Attributes
    ----------
    id : str
        Snapshot ID.
    name : str
        Snapshot name.
    status : str
        Cinder status, e.g. ``available``.
    size_gb : int
        Size of the volume when it was taken.
    created_at : str
        ISO date, in UTC.
    volume_id : str
        Volume it was taken of.
    role : Role
        Machine that volume belongs to.
    properties : Mapping[str, str]
        Its metadata.
    """

    id: str
    name: str
    status: str
    size_gb: int
    created_at: str
    volume_id: str
    role: Role
    properties: Mapping[str, str] = field(default_factory=dict)


def snapshot_list_command(cli: OpenStackCli, volume_id: str) -> Command:
    """``openstack volume snapshot list --long --volume <id>``."""
    return cli.command("volume", "snapshot", "list", "--long", "--volume", volume_id)


def parse_snapshot_list(data: Any, volume_id: str, role: Role) -> list[SnapshotInfo]:
    """Build :class:`SnapshotInfo` values from ``openstack volume snapshot list --long``.

    Parameters
    ----------
    data : Any
        Decoded JSON output; ``None`` (dry-run) gives an empty list.
    volume_id : str
        Volume whose snapshots were asked for. Those of any other volume are dropped: the
        project is shared, and a server may ignore the filter of the command.
    role : Role
        Machine the volume belongs to.
    """
    return [
        SnapshotInfo(
            id=item["ID"],
            name=item.get("Name") or "",
            status=item.get("Status") or "",
            size_gb=int(item.get("Size") or 0),
            created_at=item.get("Created At") or "",
            volume_id=volume_id,
            role=role,
            properties={str(k): str(v) for k, v in (item.get("Properties") or {}).items()},
        )
        for item in data or []
        if item.get("Volume") == volume_id
    ]


def premigrate_target(env: str, snapshot: SnapshotInfo) -> str | None:
    """Return the version a pre-migration snapshot was taken for, read in its name.

    ``None`` for any other snapshot.
    """
    pattern = rf"{re.escape(premigrate_prefix(env))}(.+)-\d{{8}}T\d{{6}}Z"
    match = re.fullmatch(pattern, snapshot.name)
    return match.group(1) if match else None


def prunable(env: str, snapshots: Iterable[SnapshotInfo]) -> list[SnapshotInfo]:
    """Choose the pre-migration snapshots that may be deleted, newest first.

    Those beyond the :data:`KEPT_SNAPSHOTS` newest *usable* ones of their machine. Snapshots
    that are not ``available`` are neither counted nor chosen.
    """
    usable = [
        snapshot
        for snapshot in snapshots
        if snapshot.status == "available" and premigrate_target(env, snapshot) is not None
    ]
    kept: dict[Role, int] = {}
    old = []
    for snapshot in sorted(usable, key=lambda s: s.created_at, reverse=True):
        kept[snapshot.role] = kept.get(snapshot.role, 0) + 1
        if kept[snapshot.role] > KEPT_SNAPSHOTS:
            old.append(snapshot)
    return old


def snapshot_delete_command(cli: OpenStackCli, snapshot_id: str) -> Command:
    """``openstack volume snapshot delete <id>``."""
    return cli.command("volume", "snapshot", "delete", snapshot_id, json_output=False)


# ---------------------------------------------------------------------------- restore


def replaced_prefix(volume: DataVolume) -> str:
    """Return the start of the names of the volumes replaced by a restore."""
    return f"{volume.name}-replaced-"


def replaced_name(volume: DataVolume, when: datetime) -> str:
    """Return the name given to a volume that a restore replaces."""
    return f"{replaced_prefix(volume)}{when:%Y%m%dT%H%M%SZ}"


def restoring_name(volume: DataVolume) -> str:
    """Return the name of a restored volume until it replaces the one in use."""
    return f"{volume.name}-restoring"


def list_command(cli: OpenStackCli) -> Command:
    """``openstack volume list``: every volume of the (shared) project."""
    return cli.command("volume", "list")


def create_command(
    cli: OpenStackCli, snapshot_id: str, name: str, volume_type: str, description: str
) -> Command:
    """``openstack volume create --snapshot <id>``, of the size of the snapshot's volume."""
    return cli.command(
        *("volume", "create", "--snapshot", snapshot_id, "--type", volume_type),
        *("--description", description, name),
    )


def rename_command(cli: OpenStackCli, volume_id: str, name: str) -> Command:
    """``openstack volume set --name <name> <id>``."""
    return cli.command("volume", "set", "--name", name, volume_id, json_output=False)


@dataclass(frozen=True)
class VolumeDetail:
    """A Cinder volume as shown by ``openstack volume show``.

    Attributes
    ----------
    id : str
        Volume ID.
    name : str
        Volume name.
    status : str
        Cinder status.
    snapshot_id : str
        Snapshot it was created from; empty for none.
    """

    id: str
    name: str
    status: str
    snapshot_id: str = ""


def show_command(cli: OpenStackCli, volume_id: str) -> Command:
    """``openstack volume show <id>``."""
    return cli.command("volume", "show", volume_id)


def parse_volume_show(data: Any) -> VolumeDetail | None:
    """Read ``openstack volume show`` (or ``create``) ``-f json``; ``None`` if unreadable."""
    if not isinstance(data, dict) or not data.get("id"):
        return None
    return VolumeDetail(
        str(data["id"]),
        str(data.get("name") or ""),
        str(data.get("status") or ""),
        str(data.get("snapshot_id") or ""),
    )


# ------------------------------------------------------------------------------ quota


@dataclass(frozen=True)
class Quota:
    """A quota of the project.

    Attributes
    ----------
    resource : str
        Name, e.g. ``snapshots``.
    limit : int
        Maximum; ``-1`` without limit.
    used : int
        In use or reserved, by anyone in the project.
    """

    resource: str
    limit: int
    used: int

    def has_room(self, amount: int) -> bool:
        """Whether ``amount`` more fits."""
        return self.limit < 0 or self.used + amount <= self.limit


def quota_command(cli: OpenStackCli) -> Command:
    """``openstack quota show --volume --usage`` (of the profile's project)."""
    return cli.command("quota", "show", "--volume", "--usage")


def parse_quotas(data: Any) -> list[Quota]:
    """Read ``openstack quota show --usage -f json``; unreadable rows are dropped."""
    quotas = []
    for item in data or []:
        try:
            used = int(item["In Use"]) + int(item["Reserved"])
            quotas.append(Quota(str(item["Resource"]), int(item["Limit"]), used))
        except (KeyError, TypeError, ValueError):
            continue
    return quotas


# ------------------------------------------------------------------------- management

ORPHAN = "orphan"
"""Management label of a volume that no stack manages (``infra apply storage`` adopts it)."""


def management(
    volume: DataVolume,
    volume_id: str,
    stack_parameters: Mapping[str, str] | None,
    stack_outputs: Mapping[str, Any] | None,
) -> str:
    """Describe how the storage stack manages an existing volume (pure).

    Parameters
    ----------
    volume : DataVolume
        The data volume of ``infra.yaml``.
    volume_id : str
        ID of the Cinder volume carrying its name.
    stack_parameters : Mapping[str, str] | None
        Current parameters of the storage stack; ``None`` when it does not exist.
    stack_outputs : Mapping[str, Any] | None
        Current outputs of the storage stack; ``None`` when it does not exist.

    Returns
    -------
    str
        ``"adopted"`` (taken over by the stack), ``"created"`` (by the stack) or
        :data:`ORPHAN` (managed by no stack).
    """
    if (stack_parameters or {}).get(volume.parameter) == volume_id:
        return "adopted"
    if (stack_outputs or {}).get(volume.output) == volume_id:
        return "created"
    return ORPHAN
