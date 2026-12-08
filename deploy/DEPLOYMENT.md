# Deploying and updating fink-fat

How `ff-ops deploy` puts the services on the machines, and the procedures to deploy a new
version or a changed configuration. The infrastructure itself (network, volumes, VMs) is
described in the [README](README.md); this document starts once `ff-ops init` is green.

- [What runs where](#what-runs-where)
- [Bundles](#bundles)
- [Image versions](#image-versions)
- [The deployment sequence](#the-deployment-sequence)
- [Procedures](#procedures)
- [When a deployment fails](#when-a-deployment-fails)

## What runs where

| Role | Containers | Persistent data |
| --- | --- | --- |
| db | `postgres` | `/srv/pgdata` (Cinder volume) |
| compute | `stream` (`fink-fat stream`) | `/srv/finkfat` (Cinder volume): engine snapshot, night journal, archive, daily log files |
| explorer | `app` (the public, read-only explorer), `app-admin` (the admin explorer, loopback port 8081), `caddy` (HTTPS on 80/443), `pgadmin` (loopback port 5050) | Docker volumes: certificates (`caddy-data`), pgAdmin settings, downloaded ephemeris (one volume per explorer instance) |

Every container has `restart: unless-stopped`: it restarts after a crash and after a reboot
of its VM, without ff-ops.

## Bundles

A *bundle* is everything a role needs to run, gathered on the workstation and sent to
`/opt/finkfat` on its VM.

| File on the VM | db | compute | explorer | Comes from |
| --- | :-: | :-: | :-: | --- |
| `compose.yml` | ✔ | ✔ | ✔ | `deploy/compose/<role>.yml` (versioned) |
| `config/engine_config.yaml` | | ✔ | ✔ | `deploy/config/engine_config.yaml` (versioned) |
| `config/stream.yaml` | | ✔ | | `deploy/config/stream.yaml` (**local**, gitignored) |
| `Caddyfile` | | | ✔ | generated from `explorer_domain` (`infra.local.yaml`) |
| `.env` | ✔ | ✔ | ✔ | generated from `infra.yaml`, `secrets.env` and the content of the mounted files |
| `history/` | ✔ | ✔ | ✔ | the last 10 deployments that passed their checks, without `.env` |
| `deployed.json` | ✔ | ✔ | ✔ | written after a successful deployment |

### Versioned, local and generated files

- **Versioned files** are the same for everyone: compose files, engine configuration
  (`config/engine_config.yaml`, whose `storage_path` must stay `/data/storage`, the compute's
  data volume; a test checks it).
- **Local files** exist on the operator's workstation only. `config/stream.yaml` names the
  Kafka broker and the consumer group of the production instance, which are not published:
  the consumer has no SASL, and a client joining the same consumer group would take
  partitions, hence alerts, from the production stream. It is created once from the
  versioned template:

  ```bash
  cp config/stream.example.yaml config/stream.yaml && chmod 600 config/stream.yaml
  # then replace the two PLACEHOLDER values
  ```

  `ff-ops config check` and `ff-ops doctor` fail if it is missing or tracked by git.
- **Generated files** are rebuilt at every deployment and never edited by hand.

### The `.env`

Each role gets only the variables its containers need:

| Role | Variables |
| --- | --- |
| db | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DB_BIND_IP`, `PG_*` (Postgres settings sized from the VM's memory) |
| compute | `FFAT_REGISTRY`, `FFAT_TAG`, `FFAT_CONFIG`, `FINK_FAT_DATABASE_URL`, `FINK_FAT_KAFKA_PASSWORD` |
| explorer | `FFAT_REGISTRY`, `FFAT_TAG`, `FFAT_CONFIG`, `FFAT_CADDYFILE`, `DATABASE_URL` (admin explorer), `READONLY_DATABASE_URL` (public explorer), `PGADMIN_EMAIL`, `PGADMIN_PASSWORD` |

`FFAT_CONFIG` and `FFAT_CADDYFILE` are fingerprints of the mounted files, set as labels of the
containers that read them. Docker Compose compares definitions, not the content of mounted
files: without these labels, a new configuration would not restart anything.

Docker Compose reads the `.env` next to `compose.yml` and replaces every `${VARIABLE}` of the
compose file with its value. Values are single-quoted, so Compose takes them literally (a `$`
in a password is safe). The file has mode `600`.

### Transport

The bundle travels as **one compressed tar archive on the standard input of `ssh`**, unpacked
in `/opt/finkfat` by `base64 -d | tar -x`. Consequences:

- no secret ever appears on a command line (visible to every user of a machine through `ps`,
  and in `--dry-run` output), nor in a file on the workstation;
- the VMs need nothing beyond `tar` and `base64`;
- files are overwritten; a file that is no longer part of the bundle stays on the VM, unused.

### The deployment record and drift

After a successful deployment, `deployed.json` records the image tag, a **fingerprint** of
the bundle's files (a hash of their names and contents, the `.env` excluded) and the date. It
holds no secret. `ff-ops status` compares it with the current state of `deploy/`:

| Column | ✔ when | Otherwise |
| --- | --- | --- |
| version | the deployed tag equals `images.tag` of `infra.yaml` | `(<tag> wanted)` and a warning |
| version (db) | `schema V1 (up to date)`: the compute's image has no other migration | `1 pending` or `conflict`; `—` when the compute cannot tell |
| config | the deployed fingerprint equals what `ff-ops deploy` would send now | `⚠ drift` |

A drift means that `deploy/` (or `explorer_domain`, or the local `stream.yaml`) changed since
the last deployment of that role: `ff-ops update <role>` aligns the machine. Since
`stream.yaml` is local, two workstations with different copies see each other's deployments
as a drift.

## Image versions

The compute and explorer images come from GHCR:

```yaml
# compose/compute.yml
image: ${FFAT_REGISTRY}/fink-fat-engine:${FFAT_TAG}
```

```
infra.yaml (images.registry, images.tag)   or   ff-ops deploy --tag <tag>
        │
        ▼
.env of the role:  FFAT_REGISTRY='ghcr.io/<owner>'  FFAT_TAG='v1.1.0'
        │  (sent in the bundle)
        ▼
docker compose pull / up  →  ghcr.io/<owner>/fink-fat-engine:v1.1.0
```

`images.tag` in `infra.yaml` is **the version that should run**: `ff-ops deploy` uses it by
default and `ff-ops status` compares the machines with it. `--tag` overrides it for one
deployment only (a test, an emergency rollback); align `infra.yaml` afterwards, otherwise the
next plain `ff-ops deploy` brings the default tag back.

To see the image names a machine resolved (without printing the `.env`'s secrets):

```bash
pdm run ff-ops ssh compute -- 'cd /opt/finkfat && docker compose config --images'
```

The db image (`postgres:<version>`) and the explorer's `caddy` and `pgadmin` images are pinned
in the compose files themselves, not by `images.tag`.

## The deployment sequence

```
ff-ops deploy [roles…] [--tag <tag>]
  check that every file of every requested role exists     (before touching any machine)
  check that the images exist (pulled in advance)
  validate the configuration with the target engine image (on the compute, if requested)
  "Proceed?"
  for each role, in the order db → compute → explorer:
    1. read the versioned and local files
    2. ssh: create /opt/finkfat; on the compute, give /srv/finkfat to UID 10001;
       copy the running deployment to history/
    3. ssh: read the memory (db only, to size Postgres)
    4. build the bundle and its .env, in memory
    5. ssh: unpack the bundle (archive on stdin)
    6. ssh: docker login (only if GHCR_READ_TOKEN is set; never for the db)
    7. ssh: docker compose pull, then docker compose up -d --remove-orphans
    8. health checks
    9. ssh: write deployed.json (only if no check failed)
  a role in error stops the loop: the next roles are not touched
```

The bundle carries `attempt.json`, which names what it was meant to run; compared with
`deployed.json`, it tells a deployment that failed midway from one that succeeded.
`deploy` prints which services were restarted and which were left as they were.

`docker compose up -d` recreates only the containers whose image, definition or mounted configuration changed:
redeploying with nothing changed restarts nothing.

| Role | Health check |
| --- | --- |
| db | `pg_isready` in the container, retried for up to two minutes (the first start runs `initdb`); then the read-only role of the public explorer is created or updated (see [The two explorer instances](#the-two-explorer-instances)) |
| compute | the stream is still running, without any restart, 30 seconds after the start |
| explorer | Caddy reaches the public explorer, and the admin explorer answers, each retried for up to two minutes; then `https://<explorer_domain>/` answers from the workstation with a valid certificate |

The code is in [`finkfat_ops/deploy.py`](finkfat_ops/deploy.py) (its module docstring maps
each step to its function); `--dry-run` prints every command without running it.

## The two explorer instances

The explorer VM runs the same explorer image twice. The `EXPLORER_ACCESS` variable of each
container selects what it allows:

| | `app` | `app-admin` |
| --- | --- | --- |
| `EXPLORER_ACCESS` | `public` | `admin` |
| Reached by | anyone, through Caddy (80/443) | the operators, through `ff-ops tunnel admin` (`http://localhost:8081`) |
| Postgres role | `fink_fat_explorer_ro`: connect and `SELECT` only, sessions read-only by default | `finkfat`, owner of the tables |
| Database writes, calls to the MPC and SkyBot | refused (`403`), and their controls are hidden | allowed |
| Orbit fit | runs, at most two at a time, and is shown without being saved | runs and is saved |
| Request rate | limited per client address (`429` beyond) | not limited |

An unset or unknown `EXPLORER_ACCESS` starts a public instance. Three independent locks keep
the public one read-only: the hidden controls, the server-side check of every action that
writes, and the Postgres role, which refuses a write even if a check is missing in the code.

`ff-ops deploy db` creates the role `fink_fat_explorer_ro` once Postgres answers, and
applies its password (`EXPLORER_RO_PASSWORD` of `secrets.env`) and its privileges again at
every deployment of the db. Its privileges cover the tables the migrations create later.
The db is deployed before the explorer, so the role exists when the public explorer starts.

## Procedures

Every procedure ends the same way: `pdm run ff-ops status` shows ✔ everywhere, then the
changed versioned files are committed.

### First deployment

Once the three stacks are applied and `ff-ops init` is green:

1. `config/stream.yaml` created from its template (see [Local files](#versioned-local-and-generated-files));
   `explorer_domain` set in `infra.local.yaml` (a name derived from the floating IP,
   `<a-b-c-d>.sslip.io`, needs no DNS request).
2. `pdm run ff-ops doctor`: everything ✔.
3. `pdm run ff-ops deploy`.
4. `pdm run ff-ops logs compute stream -f`: the schema migration is applied, then the stream
   reports `caught up with the Kafka stream` once the retained backlog is consumed.

### Deploy a new version

1. Publish a GitHub release (tag `vX.Y.Z`). CI runs, and once it is green the images are
   published as `vX.Y.Z`. Check them with `pdm run ff-ops images list`.
2. Read the release's changes for **database migrations**
   (`crates/fink-fat-sql/sql/migrations/`): see [Migrations](#migrations) below.
3. If configuration keys changed, edit `config/` against the new version
   (`pdm run ff-ops config edit engine --tag vX.Y.Z`).
4. `pdm run ff-ops update --tag vX.Y.Z`.
5. Set `images.tag: vX.Y.Z` in `infra.yaml`; `pdm run ff-ops status` then shows no warning.
6. Commit `infra.yaml` and `config/`.

```
ff-ops update [roles…] [--tag <tag>]
  read what each machine has; show what changes (image, diff of every file)
  checks, which touch no service:
    the images exist (pulled in advance)
    the configuration suits the target version (fink-fat config check)
    the database schema suits it (fink-fat db status); a pending migration is announced
  "Proceed?"
  for each machine that changes, db → compute → explorer:
    deploy, health checks
    on failure: show the logs, go back to the previous image and files, stop
  with a migration, more steps come before the compute: see Migrations below
```

`update` differs from `deploy` in three ways: it only touches the machines that change, it
checks the database schema, and it undoes a failed deployment. Machines updated before the
failing one keep the new version: `status` shows it, and `ff-ops rollback` takes them back.
`deploy` remains for a first deployment, or to send everything again.

Restarting the stream loses nothing: on `SIGTERM` it flushes its SQL outbox, keeps the open
night in its journal, and resumes from its committed Kafka offsets.

### Roll back to the previous version

```bash
pdm run ff-ops rollback                          # the machines the last command changed
pdm run ff-ops rollback compute --to <entry>     # one machine, one entry of its history
```

The image and the files (compose file, configuration, Caddyfile) come back together: a
configuration is only valid for the version it was written for. Secrets are not restored, the
current ones are used. `deploy/` and `images.tag` are left as they are: align them afterwards,
otherwise the next `update` brings back what was undone.

A rollback is refused when the earlier image does not know a migration of the database. It
cannot check an image older than `fink-fat db status` and then only warns.

After a rollback, the last change is the rollback itself: running it again returns to the
version that was left.

### Migrations

The migrations are compiled into the engine image and applied by the stream when it starts.
A binary refuses to run against a database holding a migration it does not know, so **once a
new version has migrated the database, the previous image no longer starts**: rolling back
then means restoring the database. `ff-ops update` announces the migration in its plan, and
applies it on its own, behind a restore point, before deploying the new version:

```
  checks, which touch no service: quota of the (shared) project, a working version to go back to
  "Proceed?"
  db files, if they change
  stop the stream, then Postgres (cleanly: a checkpointed volume, no crash recovery)
  snapshot of the database volume: ffat-<env>-premigrate-<tag>-<date>, waited for
  start Postgres
  fink-fat db migrate, with the new image (all or nothing, one transaction)
  compute, then explorer
```

| Failure | What happens |
| --- | --- |
| up to the migration, Ctrl-C included | Postgres and the previous version are started again; update stopped |
| the migration itself | nothing is applied; the previous version is started again |
| the result of the migration is unknown (lost connection) | the schema is read again and decides; if it cannot be read, the previous version is started again, and refuses to run if the migration was applied |
| the new version of the compute | **not undone**: the previous image refuses the database. Fix the new version, or `ff-ops db restore` |
| the new version of the explorer | goes back to its previous image, which reads the new schema |

Rules:

- migrate in the daytime and check the result before the night: what is written after the
  snapshot is not in it;
- `ff-ops deploy`, `up` and `rollback` refuse an image that would migrate an existing
  database: only `update` takes the snapshot;
- `ff-ops volume snapshots` lists the restore points; `--prune` offers to delete the oldest.

### Restore the database

```bash
pdm run ff-ops volume snapshots
pdm run ff-ops db restore <snapshot>
```

```
  refused if rows were inserted since the snapshot (--lose-recent-data to accept it)
  type the name of the snapshot
  create a volume from the snapshot; preview both stacks: anything else that changes is refused
  stop the stream, the explorer and Postgres; unmount the volume
  rename: the volume in use becomes <name>-replaced-<date>, the new one takes its name
  storage adopts the new volume; servers attaches it in place of the old one
  mount it (/etc/fstab follows), start Postgres
  start the last version of the history whose migrations match the restored schema
```

- **Nothing is deleted.** Delete the replaced volume yourself once everything is checked;
  Cinder refuses while it has snapshots. Some backends also keep a restored volume dependent
  on its snapshot, and then refuse to delete that snapshot: never force either deletion.
- **A failure before the renaming** starts everything again on the same volume. **After it**,
  the services stay stopped: run the same command again, it continues where it stopped.
- **What is written after the snapshot is lost**, and nothing sends it again: the stream
  delivers an observation once, and its nightly sync fails while the tracker refers to a lost
  one. `fink-fat convert` does not help: it needs a file of raw observations that the stream
  does not keep. Restore before a night is ingested; after one, fix the new version instead.
- `ff-ops update` records Postgres' insertion counters with its snapshots, which is how
  recent rows are detected. A snapshot taken by hand has none: `--lose-recent-data` is needed.

### Change the fink-fat configuration

```bash
pdm run ff-ops config edit engine     # or stream: opens $EDITOR (-e code: VS Code), then checks, diff
pdm run ff-ops config diff            # deploy/config compared with the machines
pdm run ff-ops config push            # diff, checks, confirmation, then deployment
pdm run ff-ops config history         # last deployments and the parameters each one changed
pdm run ff-ops config history <entry> # full diff from that deployment to what runs now
pdm run ff-ops config rollback        # back to the last different configuration
```

`push` deploys the machines that have another configuration, with the image tag they already
run: `engine_config.yaml` goes to the compute and the explorer (always the same file on both),
`stream.yaml` to the compute. Before anything is sent:

1. the files must be valid YAML, and keep the paths set by the containers' mounts;
2. a change of a *risky* parameter is announced with its consequence;
3. the deployed engine image runs `fink-fat config check` on the compute, in a container without
   network: an unknown key or an invalid value is refused. An image older than that command
   only gives a warning. Engine parameters absent from the file are listed with the default
   they take, which is how a parameter added by a new version shows up.

| Risky parameters | Consequence |
| --- | --- |
| `kalman_shared_context` | The saved states were propagated with the previous dynamical model. |
| `kfbank_config.slope_parameter_g` | The saved absolute magnitudes used the previous value. |
| `kfbank_config`: `cap_schedule`, `weight_floor`, `min_hypotheses`, `merge_position_au`, `likelihood_window` | Applied to every live lineage: pruned hypotheses cannot be recovered. |
| `advance_params`: `max_lineage_lifetime_nights`, `stale_llr_floor`, `hard_stale_nights`, `archive_min_real_updates`, `branch_cap`, `n_scan` | Applied to every live lineage: purged or pruned branches cannot be recovered. |
| `source.group_id`, `source.topics`, `source.bootstrap_servers` (stream) | The committed offsets no longer apply: the stream restarts from the oldest alert retained, and drops alerts of closed nights. |
| `ingest`, `clock` (stream) | The open night is replayed, or closed, with the new settings. |
| `source.kind`, `database` (stream) | Another source, or another use of Postgres. |

`rollback` reads the history of the compute (`--to <entry>` picks one) and leaves the files of
`deploy/config` as they are: `status` reports a drift until they are fixed and pushed. It
restores a configuration, not the tracking state: what the tracker pruned or closed in between
stays so.

Restarting the stream during a night is safe, but the open night is then replayed from its
journal with the new configuration.

- `config push` sends the whole bundle, so a modified compose file is deployed with it.
- Keep `storage_path: /data/storage` in `config/engine_config.yaml`: it is where the compute's
  data volume is mounted.
- A new `group_id` in `stream.yaml` starts a new consumer group, which begins at the oldest
  alert still retained by Fink.

### Change a pinned image (Postgres, Caddy, pgAdmin)

Edit the tag in `compose/<role>.yml`, then `pdm run ff-ops deploy <role>`.

- **Postgres minor versions** (`19.0` → `19.1`) are safe. The stream retries its writes while
  Postgres restarts.
- **Postgres major versions** (`19` → `20`) are **not** an image change: the image keeps its
  data in a directory named after the major version (`/srv/pgdata/<major>/docker`), so a new
  major version would start an **empty** database next to the old one. A major upgrade needs
  `pg_upgrade` or a dump and restore, prepared as a separate operation.

### Upgrade the system packages

Security updates are installed every night by `dnf-automatic`. For everything else, one
machine at a time, outside a night of observations for the compute and the db:

```bash
pdm run ff-ops vm upgrade compute
```

The services are stopped cleanly (the stream flushes its outbox, Postgres checkpoints), the
packages upgraded, the machine rebooted if needed, then the services are started and checked.
While the explorer reboots, no other machine can be reached: it is the bastion.

Refused when the last deployment of the machine failed midway: its services would be started
from files that never worked. `ff-ops update <role>` completes it first.

### Change the domain

Set `explorer_domain` in `infra.local.yaml` (after the DNS record of the new name points to the
floating IP), then `pdm run ff-ops deploy explorer`. Caddy obtains the new certificate on its
own.

## When a deployment fails

- **A file is missing**: `deploy` stops before touching any machine and names the file, with
  how to create it.
- **An image does not exist, or the configuration does not suit it**: `deploy` and `update`
  stop before touching any machine.
- **A step fails** (SSH, `docker compose pull`…): `deploy` stops with the command's error. The
  role keeps running what it ran before unless `up -d` already replaced its containers, but
  the new files are in place: `ff-ops status` reports it until `ff-ops update <role>`
  completes the deployment.
- **A health check fails** (`deploy`; `update` goes back on its own): the new containers are running (or restarting), `deployed.json` is
  not updated, and the next roles are not deployed. `ff-ops status` shows the role in error.
  Read `pdm run ff-ops logs <role>`, then either fix and redeploy, or go back to the previous
  tag (`--tag`), which is safe as long as no migration was applied.

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| db: `postgres accepts connections` fails | wrong settings, full disk | `ff-ops logs db` |
| compute: `stream running, no restart` fails | invalid `stream.yaml` or engine configuration, database unreachable | `ff-ops logs compute stream` |
| explorer: HTTPS check fails | DNS record not pointing to the floating IP yet, port 80 closed | `ff-ops logs explorer caddy` |
| db: `read-only role … not set up` | Postgres refused the script (its error is shown in the message) | `ff-ops logs db postgres`, then `ff-ops deploy db` |
| public explorer: `permission denied` or `password authentication failed` in its logs | role created by an older ff-ops, or a password changed without redeploying the db | `ff-ops deploy db`, then `ff-ops deploy explorer` |
| `status`: `⚠ drift` | `deploy/` changed since the last deployment | `ff-ops update <role>` |
| `status`: `runs X, infra.yaml says Y` | deployed with `--tag`, or `infra.yaml` not deployed yet | align `infra.yaml`, then `ff-ops update` |
| `status`: `Docker does not wait for the data volume at boot` | deployed by an older ff-ops | `ff-ops deploy <role>`: nothing is restarted |
| `no container` after a reboot | the data volume was not mounted: Docker stays stopped rather than writing to the boot disk | `ff-ops ssh <role> -- systemctl status docker`, check the volume, then `sudo systemctl start docker` |
| `status`: `a Kafka broker does not answer the stream`, `behind Kafka for …` | broker stopped, or network | nothing to restart: the stream reconnects and resumes at its offsets. Tell the Fink team, before the retention of the topic is reached |
| `status`: `the last deployment (X) failed` | a deployment stopped midway | fix the cause, then `ff-ops update <role>` |
