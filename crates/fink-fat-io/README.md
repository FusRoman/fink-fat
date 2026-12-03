# fink-fat-io

File I/O of the Fink-FAT engine. [`fink-fat-engine`](../fink-fat-engine/README.md)
encodes its state to bytes and decodes it back, but never opens a file. This
crate handles the files: the branch-collection snapshot, the append-only
framed logs and the archive of closed trajectories.

Every binary that runs the engine depends on it: the `fink-fat` CLI (`track`,
`convert`), [`fink-fat-stream`](../fink-fat-stream/README.md) and
[`fink-fat-eval`](../fink-fat-eval/README.md).

## Why a separate crate

- **The engine stays pure.** Its tracking logic and its file formats can be
  tested on byte buffers, without a temporary directory.
- **Crash safety lives in one place.** The CLI, the streaming driver, its
  night journal and its SQL outbox all go through the same atomic snapshot
  write and the same torn-tail repair of the logs.
- **Lighter engine.** The engine no longer depends directly on file-system
  crates such as `memmap2`.

## Modules

| Module | Files | Encoding (in `fink-fat-engine`) |
| --- | --- | --- |
| `snapshot` | `branch_collection.rkyv` | `encode_snapshot_into` / `decode_snapshot` |
| `framed_file` | any append-only `*.rkyvlog` | `framed_log` (`encode_frame`, `decode_frames`, `RawFrames`) |
| `archive` | `archived_trajectories.rkyvlog` | `framed_log` frames of `Vec<ArchivedTrajectory>`, one per night |

The paths are always given explicitly. The standard locations under the
engine's `storage_path` come from `EngineConfig::snapshot_path` and
`EngineConfig::archive_log_path`. `fink-fat-stream` keeps its own
filenames for the journal and the outbox, which are built on
`framed_file::Appender`.

Every error is an `IoError` that names the file involved. It distinguishes a
file-system failure (`File`) from an invalid snapshot (`Snapshot`) or a
corrupt log frame (`Frame`).

## Guarantees

### Snapshot

- **Read**: the file is memory-mapped, not copied to the heap. At scale,
  that copy would stay in memory throughout an already memory-heavy
  deserialization. The mapping is page-aligned, which gives rkyv the
  alignment it needs.
- **Write**: the snapshot is streamed into a `.tmp` sibling, without first
  building the whole buffer in memory. That file is fsynced, then renamed
  over the target, and the parent directory is fsynced. At any moment the
  target holds either the previous snapshot or the new one, complete.
- **Legacy files**: snapshots without a header are upgraded when they are
  read.

### Framed logs and archive

- A missing file is an empty log.
- A process killed while writing leaves at most a truncated last frame.
  Reading ignores it. Opening for append (`Appender::open`,
  `Appender::open_unread`, `archive::Appender::open`) also truncates the
  file to its last complete frame. Otherwise the stale length prefix would
  swallow every frame appended after it.
- A complete frame that fails rkyv validation is an error (a corrupt file),
  not a torn tail.
- Appends are buffered. `flush` hands them to the OS, so they survive a
  crash of the process. `sync` (`fsync`) makes them durable across a power
  loss.

## Usage

```rust,ignore
use fink_fat_io::{archive, snapshot};

let mut collection =
    snapshot::load_or_empty(&engine_config.snapshot_path(), &kalman_context, &engine_config)?;
let mut archive_log = archive::Appender::open(&engine_config.archive_log_path())?;

// After each night:
archive_log.append(&collection.archived)?;
archive_log.flush()?;
collection.archived.clear();
snapshot::save(&engine_config.snapshot_path(), &collection)?;

// Offline, the whole run's archive:
let archived = archive::read_log(&engine_config.archive_log_path())?;
```

A log of any rkyv type:

```rust,ignore
use fink_fat_io::framed_file::Appender;

let (mut log, frames_already_there) = Appender::<Vec<MyEntry>>::open(&path)?;
log.append(&entries)?;
log.sync()?;      // durable
log.truncate()?;  // empty it, durably
```

## Testing

```bash
cargo test -p fink-fat-io
```

The tests run on temporary directories. They check that each file holds
exactly the bytes the engine encodes, that the snapshot write is atomic, and
how a torn tail, a corrupt frame and a missing file are handled.
