# fink-fat-io

I/O of the Fink-FAT engine. [`fink-fat-engine`](../fink-fat-engine/README.md)
is pure: it encodes its state to bytes and decodes it back, parses its
configuration and the UT1 data from text, and takes the ephemeris already
loaded, but never opens a file, reads the environment or the clock, or goes on
the network. This crate does all of that: the branch-collection snapshot, the
append-only framed logs, the archive of closed trajectories, the
configuration file, the JPL ephemeris and UT1 data, and the log files.

Every binary that runs the engine depends on it: the `fink-fat` CLI (`track`,
`convert`, `stream`), [`fink-fat-stream`](../fink-fat-stream/README.md),
[`fink-fat-eval`](../fink-fat-eval/README.md) and the server side of
[`fink-fat-explorer`](../fink-fat-explorer/README.md).

## Why a separate crate

- **The engine stays pure.** Its tracking logic and its file formats can be
  tested on byte buffers, without a temporary directory.
- **One place for the outside world.** A missing file, an unreachable JPL or
  an invalid environment override is handled here, the same way for every
  binary.
- **Crash safety lives in one place.** The CLI, the streaming driver, its
  night journal and its SQL outbox all go through the same atomic snapshot
  write and the same torn-tail repair of the logs.
- **Lighter engine.** The engine no longer depends directly on `memmap2`,
  `ureq`, `directories` or `tracing-appender`.

## Modules

| Module | Files | Encoding (in `fink-fat-engine`) |
| --- | --- | --- |
| `snapshot` | `branch_collection.rkyv` | `encode_snapshot_into` / `decode_snapshot` |
| `framed_file` | any append-only `*.rkyvlog` | `framed_log` (`encode_frame`, `decode_frames`, `RawFrames`) |
| `archive` | `archived_trajectories.rkyvlog` | `framed_log` frames of `Vec<ArchivedTrajectory>`, one per night |
| `config` | the YAML configuration file, `FINK_FAT__*` variables | `EngineConfig::from_yaml_and_env` |
| `ephem` | JPL ephemeris kernels (downloaded into `outfit`'s cache) | `EphemState::new`, `KalmanContextConfig::build` |
| `ut1` | JPL EOP2 file (network, `<user cache>/fink_fat/eop2/`), clock | `ut1::parse`, `ut1::Freshness` |
| `logging` | daily-rotated log files under `storage_path`, terminal | `logging::filter::filter_directive` |

The paths are always given explicitly. The standard locations under the
engine's `storage_path` come from `EngineConfig::snapshot_path` and
`EngineConfig::archive_log_path`. `fink-fat-stream` keeps its own
filenames for the journal and the outbox, which are built on
`framed_file::Appender`.

File errors are `IoError`s, which always name the file involved. They
distinguish a file-system failure (`File`) from an invalid snapshot
(`Snapshot`), a corrupt log frame (`Frame`), an invalid configuration
(`Config`) or a non-Unicode override (`NonUnicodeEnv`). The modules that also
deal with the network or a global subscriber have their own error:
`ephem::EphemError`, `ut1::Ut1LoadError`, `logging::LogInitError`.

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
- **Other versions**: a snapshot without the header, or of another format
  version, is refused with an error naming it; there is no upgrade.
- **Run identity**: `load_or_start` (used by `track` and the stream) makes
  sure the collection belongs to a tracking run. A snapshot without a
  `RunId` (a new storage, or a file older than run ids) gets a random one,
  and is written **at once**, before the collection can be published
  anywhere: a run id recorded in the database but lost to a crash would make
  the next start look like another run.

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

### Configuration

- `config::load_engine_config(path)` reads the file, then passes the
  `FINK_FAT__*` variables of the process to the engine, which merges them
  over the YAML (`FINK_FAT__LINEAGE_FILTER__GATE_CHI2=50`, names case-insensitive).
- Other variables are not passed. A `FINK_FAT__*` variable whose value is
  not valid Unicode is an error.

### Ephemeris and UT1

- `ephem::build_kalman_context(&config.kalman_shared_context)` loads the
  ephemeris named by the configuration (with the main-belt asteroid
  kernel), then the UT1 data, and returns the shared `KalmanContext`. A
  failure is an `EphemError`, never a panic.
- UT1 data is kept in `<user cache>/fink_fat/eop2/`. A copy younger than a
  day is used without network. Otherwise the file is downloaded (3 tries,
  5 s apart), checked, and replaced atomically. If the JPL is unreachable,
  any older copy is used, with a warning that gets louder after 60 days.
  Without a copy, loading fails.

### Logging

- `logging::init_subscriber` installs the global subscriber: a daily-rotated
  file under `storage_path` (no ANSI colors), pruned beyond the retention,
  and optionally the terminal. The filter comes from the engine
  configuration and the `--log-target` overrides.

## Usage

```rust,ignore
use fink_fat_io::{archive, config, ephem, snapshot};

let engine_config = config::load_engine_config(&config_path)?;
let kalman_context = ephem::build_kalman_context(&engine_config.kalman_shared_context)?;

let mut collection =
    snapshot::load_or_start(&engine_config.snapshot_path(), &kalman_context, &engine_config)?;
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

The tests run on temporary directories, without network. They check that each
file holds exactly the bytes the engine encodes, that the snapshot write is
atomic, and how a torn tail, a corrupt frame and a missing file are handled.
The UT1 tests replace the download and the clock: fresh, stale and absent
copies, retries, an unreachable JPL, an incomplete answer. The configuration
tests cover a missing or invalid file and the selection of the overrides.
