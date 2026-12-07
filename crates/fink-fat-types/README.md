# fink-fat-types

Domain types shared by several fink-fat crates, with no I/O and only
wasm-compatible dependencies, so that the web client of `fink-fat-explorer`
can use them as well as the engine, the SQL writers and the CLI:

- `LineageClass`: how much evidence a lineage holds (seed, young, protected),
  decided by the engine and stored in `lineage_status.class`;
- `QualityTier`: the orbit-fit quality cascade that decides whether a lineage
  is worth submitting to the MPC, shared by `fink-fat submit` and the
  explorer.

The SQL that reads the inputs of the quality tier lives in `fink-fat-sql`
(`queries::quality_tier` module), next to the schema it reads.
