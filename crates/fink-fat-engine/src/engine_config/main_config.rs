use camino::{Utf8Path, Utf8PathBuf};
use config::{Config, Environment, File, FileFormat};
use serde::{Deserialize, Serialize};

use crate::seeding::config::SeedingConfig;

use crate::engine_config::{
    CONFIGURATION_VERSION, Validate,
    error::{ConfigError, FieldError, ValidationErrors, prefix_errors},
    kalman_context::KalmanContextConfig,
    lifecycle_config::LifecycleConfig,
    lineage_filter_config::LineageFilterConfig,
    log_level::LogLevel,
    night_advance_params::NightAdvanceParams,
    validate_helpers::check_non_empty,
};

/// Root configuration for the engine (serde-friendly).
///
/// This struct is the single entry point for configuration consumed by the
/// engine at runtime.
///
/// Behavior
/// --------
/// - Unknown keys are rejected (`deny_unknown_fields`) to catch YAML typos early.
/// - Missing fields are filled from defaults (`serde(default)` + [`Default`]).
///
/// Fields
/// ------
/// - `version`: schema version. Must match the expected version in
///   [`EngineConfig::validate`].
/// - `kalman_shared_context`: shared ephemeris/UT1 state and Kalman
///   propagation/update tuning ([`KalmanContextConfig`]).
/// - `lineage_filter`: gate, search-region and photometric settings of the
///   lineage filters ([`LineageFilterConfig`]).
/// - `seeding`: the seeding of new objects ([`SeedingConfig`]).
/// - `advance_params`: tuning for advancing every lineage by one night
///   ([`NightAdvanceParams`]).
/// - `lifecycle`: which lineages are protected from automatic removal
///   ([`LifecycleConfig`]).
/// - `healpix_depth`: HEALPix tessellation depth for spatial binning.
/// - `storage_path`: root directory for on-disk artifacts produced by the pipeline.
/// - `log_level`: minimum tracing/log level for the CLI subscriber.
///
/// Notes
/// -----
/// - `storage_path` is stored as a private field and exposed through
///   accessors to keep the public API stable.
/// - The storage path is stored as a UTF-8 string and exposed as `Utf8Path`
///   for ergonomics and OS-independent handling.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Schema version for forward compatibility.
    pub version: u32,

    /// Shared ephemeris/UT1 state and Kalman propagation/update tuning,
    /// built once at startup by `fink_fat_io::ephem::build_kalman_context`.
    /// See [`KalmanContextConfig`].
    pub kalman_shared_context: KalmanContextConfig,

    /// Gate, search-region and photometric settings of the lineage
    /// filters. See [`LineageFilterConfig`].
    pub lineage_filter: LineageFilterConfig,

    /// The seeding of new objects: intra-night linking, inter-night search
    /// and initial orbit determination. See [`SeedingConfig`].
    pub seeding: SeedingConfig,

    /// Tuning parameters for advancing every lineage by one night. See
    /// [`NightAdvanceParams`].
    pub advance_params: NightAdvanceParams,

    /// Lineage classes: which stale lineages go to the trash instead of
    /// being archived or discarded by the engine. See [`LifecycleConfig`].
    pub lifecycle: LifecycleConfig,

    /// Healpix depth used for spatial binning (nested representation).
    ///
    /// Overview
    /// --------
    /// Controls the angular resolution of the HEALPix tessellation used to
    /// index sky positions (via `cdshealpix`, nested scheme).
    ///
    /// The subdivision follows:
    /// - `nside = 2^depth`
    /// - `npix = 12 × nside²`
    ///
    /// Increasing `depth`:
    /// - increases the number of pixels,
    /// - decreases pixel angular size,
    /// - improves spatial selectivity.
    ///
    /// Role in the engine
    /// ------------------
    /// Indexes each visit's detections, so that a lineage's cone query
    /// ([`SearchRegion`](crate::topocentric_kf::search_region::SearchRegion))
    /// only scans the cells it overlaps.
    ///
    /// Trade-off
    /// ---------
    /// - Low depth → coarse grid → more candidates per pixel (higher fan-out).
    /// - High depth → fine grid → better pruning but more indexing overhead.
    ///
    /// Typical values in astronomical use cases are between 5 and 12.
    pub healpix_depth: u8,

    /// Root directory used for persistence (seeds, edges, trajectories, logs).
    ///
    /// The directory is stored as a UTF-8 string and exposed via:
    /// - [`EngineConfig::storage_path`] (`&Utf8Path`)
    /// - [`EngineConfig::storage_path_buf`] (`Utf8PathBuf`)
    storage_path: String,

    /// Minimum log level that the CLI subscriber will record.
    ///
    /// Accepted YAML values: `"trace"`, `"debug"`, `"info"`, `"warn"`, `"error"`.
    /// Defaults to `"info"`. This value is only read by the CLI; the engine
    /// itself only emits tracing events and does not install any subscriber.
    pub log_level: LogLevel,

    /// Per-target log level overrides (tracing target name → level). Empty by
    /// default — every target then falls back to `log_level`. See
    /// [`crate::logging::registry::all_targets`] for the list of valid target
    /// names, and [`crate::logging::registry::build_env_filter_directive`] for
    /// how this combines with `log_level` into an `EnvFilter` directive.
    #[serde(default)]
    pub log_targets: std::collections::BTreeMap<String, LogLevel>,

    /// Number of daily log files to keep on disk when `--logs` is enabled —
    /// the oldest files beyond this count are deleted automatically on
    /// rotation. Log rotation is daily, so this is equivalently "how many
    /// days of logs to retain". `0` disables deletion (unlimited retention).
    /// Defaults to 5. Only read by the CLI; the engine itself never installs
    /// a subscriber or touches the filesystem for logging.
    #[serde(default = "default_log_retention_days")]
    pub log_retention_days: usize,
}

fn default_log_retention_days() -> usize {
    5
}

impl Default for EngineConfig {
    /// Default engine configuration.
    ///
    /// Defaults are chosen to be safe and conservative for typical pipelines:
    /// - version 1 schema,
    /// - the seeding settings validated on the Rubin simulation,
    /// - defaults for the Kalman context and lineage-filter sections as
    ///   documented on their respective types,
    /// - `./storage` as the persistence root.
    fn default() -> Self {
        Self {
            version: CONFIGURATION_VERSION,
            kalman_shared_context: KalmanContextConfig::default(),
            lineage_filter: LineageFilterConfig::default(),
            seeding: SeedingConfig::default(),
            advance_params: NightAdvanceParams::default(),
            lifecycle: LifecycleConfig::default(),
            healpix_depth: 8,
            storage_path: "./storage".to_string(),
            log_level: LogLevel::default(),
            log_targets: std::collections::BTreeMap::new(),
            log_retention_days: default_log_retention_days(),
        }
    }
}

impl EngineConfig {
    /// Prefix of the environment variables that override the YAML file
    /// (matched case-insensitively), e.g.
    /// `FINK_FAT__LINEAGE_FILTER__GATE_CHI2`.
    pub const ENV_PREFIX: &'static str = "FINK_FAT";

    /// Separator after [`Self::ENV_PREFIX`] and between the nested keys of
    /// an environment override.
    pub const ENV_SEPARATOR: &'static str = "__";

    /// Return the storage root as a borrowed UTF-8 path.
    ///
    /// This is the recommended accessor for read-only operations.
    pub fn storage_path(&self) -> &Utf8Path {
        Utf8Path::new(&self.storage_path)
    }

    /// Return the storage root as an owned UTF-8 path buffer.
    ///
    /// This is useful when the caller needs to join paths or store the result.
    pub fn storage_path_buf(&self) -> Utf8PathBuf {
        Utf8PathBuf::from(&self.storage_path)
    }

    /// Path the `BranchCollection` snapshot is (or would be) written to —
    /// `storage_path_buf().join(SNAPSHOT_FILENAME)`.
    pub fn snapshot_path(&self) -> Utf8PathBuf {
        self.storage_path_buf()
            .join(crate::topocentric_kf::branching::SNAPSHOT_FILENAME)
    }

    /// Path to the append-only log of archived trajectories — see
    /// [`crate::topocentric_kf::branching::ARCHIVE_LOG_FILENAME`]. Sibling of
    /// [`Self::snapshot_path`] under `storage_path`.
    pub fn archive_log_path(&self) -> Utf8PathBuf {
        self.storage_path_buf()
            .join(crate::topocentric_kf::branching::ARCHIVE_LOG_FILENAME)
    }

    /// Parse and validate an [`EngineConfig`] from YAML text, without any
    /// environment override.
    ///
    /// Equivalent to [`Self::from_yaml_and_env`] with an empty environment.
    ///
    /// # Errors
    /// See [`Self::from_yaml_and_env`].
    pub fn from_yaml_str(yaml: &str) -> Result<Self, ConfigError> {
        Self::from_yaml_and_env(yaml, std::iter::empty())
    }

    /// Parse and validate an [`EngineConfig`] from YAML text overlaid by
    /// environment overrides.
    ///
    /// The environment is given as `(name, value)` pairs, so this function
    /// reads nothing from the process: `fink_fat_io::config` passes the
    /// real environment, tests pass their own.
    ///
    /// Behavior
    /// --------
    /// A `config::Config` is built from two sources, the later one winning:
    ///
    /// 1) the YAML text;
    /// 2) the variables named [`Self::ENV_PREFIX`] + [`Self::ENV_SEPARATOR`] +
    ///    key path (nested keys separated by [`Self::ENV_SEPARATOR`], names
    ///    case-insensitive, values parsed as numbers or booleans when they
    ///    can be). Other variables are ignored.
    ///
    /// The merged config is deserialized into [`EngineConfig`], then validated with
    /// [`EngineConfig::validate`].
    ///
    /// Missing sections/fields fall back to their Rust [`Default`] purely
    /// through each type's `#[serde(default)]` attribute — there is
    /// deliberately **no** separate "defaults" source merged in ahead of the
    /// YAML (unlike an earlier version of this loader). Layering a
    /// `Config::try_from(&EngineConfig::default())` source ahead of the YAML
    /// made every externally-tagged enum field (e.g.
    /// `advance_params.radius_strategy`) impossible to override to a
    /// different variant: `config` merges nested tables key-by-key rather
    /// than replacing them wholesale, so the default's single-key table
    /// (e.g. `{"Clamped": {...}}`) and the YAML override's single-key table
    /// would merge into a two-key table,
    /// which `config`'s enum deserializer rejects (it requires a table with
    /// exactly one key, or a bare string for unit variants).
    ///
    /// Arguments
    /// ---------
    /// - `yaml`: the configuration file's content.
    /// - `env`: environment variables, as `(name, value)` pairs.
    ///
    /// Return
    /// ------
    /// - `Ok(EngineConfig)` if parsing + deserialization + validation succeed.
    /// - `Err(ConfigError)` otherwise.
    ///
    /// Errors
    /// ------
    /// - [`ConfigError::ConfigRs`] for parse/merge/deserialization failures
    ///   (including an override value of the wrong type).
    /// - [`ConfigError::Validation`] for any semantic invariant violated
    ///   anywhere in the configuration tree (schema version, numeric ranges,
    ///   cross-field consistency, ...) — see [`ValidationErrors`] for every
    ///   field that failed, not just the first one.
    ///
    /// Notes
    /// -----
    /// - Unknown keys in YAML (or env) are rejected because `EngineConfig` and
    ///   every nested struct use `deny_unknown_fields`.
    pub fn from_yaml_and_env(
        yaml: &str,
        env: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self, ConfigError> {
        let cfg: EngineConfig = Config::builder()
            .add_source(File::from_str(yaml, FileFormat::Yaml))
            .add_source(
                Environment::with_prefix(Self::ENV_PREFIX)
                    .separator(Self::ENV_SEPARATOR)
                    .try_parsing(true)
                    .source(Some(env.into_iter().collect())),
            )
            .build()?
            .try_deserialize()?;

        cfg.validate()
            .map_err(|errs| ConfigError::Validation(ValidationErrors(errs)))?;
        Ok(cfg)
    }
}

impl Validate for EngineConfig {
    /// Validate numeric ranges and cross-field consistency across the whole
    /// configuration tree, accumulating **every** failure instead of
    /// stopping at the first one.
    ///
    /// Validation performed
    /// --------------------
    /// - Schema version: `version` must be `1`.
    /// - `storage_path`: must be non-empty and must not already exist as a file.
    /// - `healpix_depth`: must be `≤ 29`.
    /// - Every nested section, delegated to its own
    ///   [`Validate`] implementation and re-prefixed with the field name
    ///   (`kalman_shared_context`, `lineage_filter`, `seeding`,
    ///   `advance_params`, `lifecycle`).
    /// - `log_level`, `log_targets` and `log_retention_days` are not
    ///   validated here (`log_level` is checked by serde; the CLI resolves
    ///   `log_targets`).
    ///
    /// Return
    /// ------
    /// - `Ok(())` if the configuration is valid.
    /// - `Err(Vec<FieldError>)` listing every invalid field found, if any.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();

        if self.version != CONFIGURATION_VERSION {
            errors.push(
                FieldError::new(
                    "version",
                    format!("unsupported schema version {}", self.version),
                )
                .with_hint("set version: 1, the only schema version currently supported"),
            );
        }

        let storage_path = self.storage_path();
        if let Some(e) = check_non_empty(
            "storage_path",
            storage_path.as_str(),
            "set storage_path to a directory path, e.g. \"./storage\"",
        ) {
            errors.push(e);
        } else if storage_path.is_file() {
            errors.push(
                FieldError::new(
                    "storage_path",
                    format!("must be a directory, got file path '{storage_path}'"),
                )
                .with_hint("point storage_path at a directory (existing or not), not a file"),
            );
        }

        if self.healpix_depth > 29 {
            errors.push(
                FieldError::new(
                    "healpix_depth",
                    format!("must be between 0 and 29, got {}", self.healpix_depth),
                )
                .with_hint("set healpix_depth to a value in [0, 29], e.g. 8"),
            );
        }

        if let Err(e) = self.kalman_shared_context.validate() {
            errors.extend(prefix_errors(e, "kalman_shared_context"));
        }
        if let Err(e) = self.lineage_filter.validate() {
            errors.extend(prefix_errors(e, "lineage_filter"));
        }
        if let Err(e) = self.seeding.validate() {
            errors.extend(prefix_errors(e, "seeding"));
        }
        if let Err(e) = self.advance_params.validate() {
            errors.extend(prefix_errors(e, "advance_params"));
        }
        if let Err(e) = self.lifecycle.validate() {
            errors.extend(prefix_errors(e, "lifecycle"));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

#[cfg(test)]
mod engine_config_tests {

    use super::*;

    use approx::{assert_relative_eq, assert_ulps_eq};
    use proptest::prelude::*;

    use crate::topocentric_kf::search_region::RadiusStrategy;

    /* --------------------------------------------------------------------- */
    /*  Helpers                                                              */
    /* --------------------------------------------------------------------- */

    fn load_from_yaml_str(yaml: &str) -> Result<EngineConfig, ConfigError> {
        EngineConfig::from_yaml_str(yaml)
    }

    /// `(name, value)` environment pairs, as `from_yaml_and_env` takes them.
    fn env(vars: &[(&str, &str)]) -> Vec<(String, String)> {
        vars.iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    /* --------------------------------------------------------------------- */
    /*  Unit helpers (expected values)                                        */
    /* --------------------------------------------------------------------- */

    fn days_from_minutes(min: f64) -> f64 {
        min / 1440.0
    }

    fn rad_from_arcmin(arcmin: f64) -> f64 {
        (arcmin / 60.0).to_radians()
    }

    fn rad_per_day_from_arcsec_per_hour(arcsec_per_hour: f64) -> f64 {
        // arcsec/hour * 24 = arcsec/day ; /3600 = deg/day ; deg -> rad
        ((arcsec_per_hour * 24.0) / 3600.0).to_radians()
    }

    /* --------------------------------------------------------------------- */
    /*  Deterministic unit tests                                              */
    /* --------------------------------------------------------------------- */

    #[test]
    fn default_engine_config_is_valid() {
        let cfg = EngineConfig::default();
        cfg.validate()
            .expect("EngineConfig::default() must be valid");
    }

    #[test]
    fn load_yaml_minimal_uses_defaults_and_validates() {
        let cfg = load_from_yaml_str(
            r#"
version: 1
"#,
        )
        .expect("config should load");

        assert_eq!(cfg.version, CONFIGURATION_VERSION);

        // A few stable default checks:
        assert_eq!(cfg.storage_path(), Utf8Path::new("./storage"));

        assert_ulps_eq!(
            cfg.seeding.intra_night.first_pass.max_dt,
            5.0 / 24.0,
            max_ulps = 0
        );
    }

    #[test]
    fn load_yaml_rejects_unknown_top_level_keys() {
        let err = load_from_yaml_str(
            r#"
version: 1
unknown_key: 123
"#,
        )
        .unwrap_err();

        matches!(err, ConfigError::ConfigRs(_))
            .then_some(())
            .expect("expected ConfigError::ConfigRs (serde deny_unknown_fields)");
    }

    #[test]
    fn load_yaml_rejects_unknown_nested_keys() {
        // `seeding.intra_night` has `deny_unknown_fields`.
        let err = load_from_yaml_str(
            r#"
version: 1
seeding:
  intra_night:
    min_span: "10 min"
    not_a_real_field: 1
"#,
        )
        .unwrap_err();

        matches!(err, ConfigError::ConfigRs(_))
            .then_some(())
            .expect("expected ConfigError::ConfigRs (nested deny_unknown_fields)");
    }

    #[test]
    fn validate_rejects_unsupported_version() {
        let err = load_from_yaml_str(
            r#"
version: 2
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::Validation(errs) => {
                assert!(errs.0.iter().any(|e| e.field == "version"));
            }
            _ => panic!("expected ConfigError::Validation, got {err:?}"),
        }
    }

    #[test]
    fn validate_rejects_an_invalid_intra_night_pass() {
        // max_dt < 0
        let err = load_from_yaml_str(
            r#"
version: 1
seeding:
  intra_night:
    first_pass:
      max_dt: -0.01
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::Validation(errs) => {
                assert!(
                    errs.0
                        .iter()
                        .any(|e| e.field == "seeding.intra_night.first_pass.max_dt")
                );
            }
            _ => panic!("expected ConfigError::Validation, got {err:?}"),
        }
    }

    #[test]
    fn validate_rejects_an_empty_distance_band() {
        // rho_max <= rho_min
        let err = load_from_yaml_str(
            r#"
version: 1
seeding:
  inter_night:
    first_pass:
      bands:
        - { rho_min: 2.0, rho_max: 1.0, max_delay: 15 }
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::Validation(errs) => {
                assert!(
                    errs.0
                        .iter()
                        .any(|e| e.field == "seeding.inter_night.first_pass.bands[0].rho_max")
                );
            }
            _ => panic!("expected ConfigError::Validation, got {err:?}"),
        }
    }

    #[test]
    fn yaml_can_override_enum_fields_to_a_non_default_variant() {
        // Regression test: overriding an externally-tagged enum field to a
        // variant *other* than its Rust default used to fail, because the
        // configuration loader used to merge a
        // `Config::try_from(&EngineConfig::default())` source ahead of the
        // YAML file, and `config` merges nested tables key-by-key rather than
        // replacing them.
        let cfg = load_from_yaml_str(
            r#"
version: 1
advance_params:
  radius_strategy: Covariance
"#,
        )
        .expect("overriding radius_strategy to a non-default variant should load");

        assert_eq!(
            cfg.advance_params.radius_strategy,
            RadiusStrategy::Covariance
        );

        // Fields not present in the YAML section must still fall back to
        // their Rust defaults (purely via serde(default), with no merged
        // "defaults" source involved anymore).
        assert_relative_eq!(cfg.lineage_filter.gate_chi2, 23.0, epsilon = 1e-15);
    }

    #[test]
    fn validate_accumulates_every_error_across_the_whole_tree() {
        // Three independently-invalid fields at once: schema version, a
        // seeding.* field, and a lineage_filter.* field. All three must show
        // up in the same Err, not just the first one encountered.
        let err = load_from_yaml_str(
            r#"
version: 2
seeding:
  iod:
    max_normalized_rms: -1.0
lineage_filter:
  gate_chi2: -5.0
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::Validation(errs) => {
                let fields: Vec<&str> = errs.0.iter().map(|e| e.field.as_str()).collect();
                assert!(fields.contains(&"version"), "fields = {fields:?}");
                assert!(
                    fields.contains(&"seeding.iod.max_normalized_rms"),
                    "fields = {fields:?}"
                );
                assert!(
                    fields.contains(&"lineage_filter.gate_chi2"),
                    "fields = {fields:?}"
                );
            }
            _ => panic!("expected ConfigError::Validation, got {err:?}"),
        }
    }

    #[test]
    fn env_overrides_yaml_and_defaults() {
        let yaml = r#"
version: 1
seeding:
  intra_night:
    residual_sigma: 6.0
"#;
        // env > yaml > defaults
        let cfg = EngineConfig::from_yaml_and_env(
            yaml,
            env(&[
                ("FINK_FAT__SEEDING__INTRA_NIGHT__RESIDUAL_SIGMA", "4.0"),
                ("FINK_FAT__SEEDING__INTRA_NIGHT__MAX_MAG_DIFFERENCE", "1.5"),
            ]),
        )
        .expect("config should load with env overrides");

        assert_relative_eq!(cfg.seeding.intra_night.residual_sigma, 4.0, epsilon = 1e-15);
        assert_relative_eq!(
            cfg.seeding.intra_night.max_mag_difference,
            1.5,
            epsilon = 1e-15
        );
    }

    #[test]
    fn env_prefix_is_case_insensitive_and_other_variables_are_ignored() {
        let cfg = EngineConfig::from_yaml_and_env(
            "version: 1\n",
            env(&[
                ("fink_fat__seeding__intra_night__residual_sigma", "4.0"),
                ("PATH", "/usr/bin"),
                ("FINK_FAT_SEEDING__INTRA_NIGHT__RESIDUAL_SIGMA", "3.0"),
            ]),
        )
        .expect("config should load");

        assert_relative_eq!(cfg.seeding.intra_night.residual_sigma, 4.0, epsilon = 1e-15);
    }

    #[test]
    fn env_bad_value_fails_to_load() {
        let err = EngineConfig::from_yaml_and_env(
            "version: 1\n",
            env(&[(
                "FINK_FAT__SEEDING__INTRA_NIGHT__RESIDUAL_SIGMA",
                "not-a-number",
            )]),
        )
        .unwrap_err();
        match err {
            ConfigError::ConfigRs(_) => {}
            _ => panic!("expected ConfigError::ConfigRs, got {err:?}"),
        }
    }

    #[test]
    fn invalid_yaml_fails_to_load() {
        let err = load_from_yaml_str("version: [1\n").unwrap_err();
        assert!(
            matches!(err, ConfigError::ConfigRs(_)),
            "expected ConfigError::ConfigRs, got {err:?}"
        );
    }

    #[test]
    fn yaml_accepts_units_for_the_seeding() {
        // min_span: "86.4 min" = 0.06 day
        // first_pass.max_angular_speed: "180 arcsec/hour"
        //   = 180 arcsec * 24 = 4320 arcsec/day = 1.2 deg/day
        let cfg = load_from_yaml_str(
            r#"
version: 1

seeding:
  intra_night:
    min_span: "86.4 min"
    first_pass:
      max_angular_speed: "180 arcsec/hour"
  inter_night:
    miss_max: "9 arcmin"
    disk_noise: "48 arcsec"
"#,
        )
        .expect("config should load with unit strings");

        // Time → days
        assert_relative_eq!(cfg.seeding.intra_night.min_span, 0.06, epsilon = 1e-15);

        // Angles → radians
        let expected_miss = (9.0_f64 / 60.0).to_radians();
        assert_relative_eq!(
            cfg.seeding.inter_night.miss_max,
            expected_miss,
            max_relative = 1e-13
        );
        let expected_noise = (48.0_f64 / 3600.0).to_radians();
        assert_relative_eq!(
            cfg.seeding.inter_night.disk_noise,
            expected_noise,
            max_relative = 1e-13
        );

        // Angular speed → rad/day
        let expected_speed = (1.2_f64).to_radians();
        assert_relative_eq!(
            cfg.seeding.intra_night.first_pass.max_angular_speed,
            expected_speed,
            max_relative = 1e-13
        );
    }

    #[test]
    fn yaml_rejects_invalid_unit_strings() {
        let err = load_from_yaml_str(
            r#"
version: 1
seeding:
  inter_night:
    miss_max: "10 parsec"
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::ConfigRs(_) => {}
            _ => panic!("expected ConfigError::ConfigRs, got {err:?}"),
        }
    }

    #[test]
    fn yaml_rejects_invalid_rate_syntax() {
        // Missing "/day" or "/hour" etc.
        let err = load_from_yaml_str(
            r#"
version: 1
seeding:
  intra_night:
    first_pass:
      max_angular_speed: "10 arcmin"
"#,
        )
        .unwrap_err();

        match err {
            ConfigError::ConfigRs(_) => {}
            _ => panic!("expected ConfigError::ConfigRs, got {err:?}"),
        }
    }

    #[test]
    fn numeric_values_still_pass_through_unchanged() {
        // For numeric YAML, we expect an exact float parse for this literal in practice;
        // but to avoid brittle parsing edge cases, we validate at 0 ulps for the exact literal.
        let cfg = load_from_yaml_str(
            r#"
version: 1
seeding:
  intra_night:
    min_span: 0.123456
"#,
        )
        .expect("numeric values should still be accepted");

        assert_ulps_eq!(cfg.seeding.intra_night.min_span, 0.123456, max_ulps = 0);
    }

    /* --------------------------------------------------------------------- */
    /*  Property-based tests (proptest)                                       */
    /* --------------------------------------------------------------------- */

    proptest! {
        // Keep the number of cases reasonable to avoid slow CI.
        #![proptest_config(ProptestConfig { cases: 64, .. ProptestConfig::default() })]

        #[test]
        fn prop_units_minutes_to_days_min_span(minutes in 0u32..10_000u32) {
            let minutes_f = minutes as f64;

            let yaml = format!(r#"
version: 1
seeding:
  intra_night:
    min_span: "{} min"
"#, minutes);

            let cfg = load_from_yaml_str(&yaml).expect("config should load");
            let expected = days_from_minutes(minutes_f);

            // Small epsilon: exact rational / 1440 in f64.
            assert_relative_eq!(cfg.seeding.intra_night.min_span, expected, epsilon = 1e-15);
        }

        #[test]
        fn prop_units_arcsec_per_hour_to_rad_per_day_first_pass_speed(arcsec_per_hour in 1u32..700u32) {
            // Below the second pass's 300′/day (750″/hour): a valid config.
            let x = arcsec_per_hour as f64;

            let yaml = format!(r#"
version: 1
seeding:
  intra_night:
    first_pass:
      max_angular_speed: "{} arcsec/hour"
"#, arcsec_per_hour);

            let cfg = load_from_yaml_str(&yaml).expect("config should load");
            let expected = rad_per_day_from_arcsec_per_hour(x);

            assert_relative_eq!(
                cfg.seeding.intra_night.first_pass.max_angular_speed,
                expected,
                max_relative = 1e-13
            );
        }

        #[test]
        fn prop_units_arcmin_to_rad_miss_max(arcmin in 1u32..60_000u32) {
            let arcmin_f = arcmin as f64;

            let yaml = format!(r#"
version: 1
seeding:
  inter_night:
    miss_max: "{} arcmin"
"#, arcmin);

            let cfg = load_from_yaml_str(&yaml).expect("config should load");
            let expected = rad_from_arcmin(arcmin_f);

            assert_relative_eq!(cfg.seeding.inter_night.miss_max, expected, max_relative = 1e-13);
        }
    }
}
