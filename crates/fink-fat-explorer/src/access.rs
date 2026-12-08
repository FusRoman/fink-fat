//! Access level of this explorer instance: the public, read-only instance, or
//! the private admin instance.
//!
//! One binary serves both. The `EXPLORER_ACCESS` environment variable,
//! read once at startup, selects the level; a missing or unknown value
//! starts a [`AccessLevel::Public`] instance, so a configuration mistake
//! never opens the writes.
//!
//! Three independent locks keep the public instance read-only:
//!
//! 1. the UI hides the controls that write ([`use_access_level`],
//!    [`AdminOnly`]) — comfort only, a direct call still reaches the server;
//! 2. every server function that writes to the database or calls a costly
//!    external service starts with [`require_admin`], which answers
//!    `403 Forbidden` on the public instance;
//! 3. the public instance connects to Postgres with a role that can only
//!    `SELECT`, which refuses a write even if a check is missing in the code.
//!
//! [`ADMIN_SERVER_FNS`] and [`PUBLIC_SERVER_FNS`] classify every server
//! function of the crate; a test fails when one is missing from both lists
//! or when an admin one does not call [`require_admin`].

use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

/// Name of the environment variable selecting the access level.
pub const ACCESS_ENV_VAR: &str = "EXPLORER_ACCESS";

/// What an explorer instance lets its visitors do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccessLevel {
    /// Read-only: browsing, public orbit fits that are not saved, the public
    /// API. The default, so that an unset or mistyped variable fails closed.
    #[default]
    Public,
    /// Everything, including the database writes and the calls to the MPC
    /// and SkyBot services.
    Admin,
}

impl AccessLevel {
    /// Parses the value of [`ACCESS_ENV_VAR`].
    ///
    /// # Arguments
    ///
    /// * `value` — the variable's value, `None` when it is unset.
    ///
    /// # Returns
    ///
    /// [`AccessLevel::Public`] for an unset or blank value; the level named
    /// by `public` or `admin`, ignoring case and surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Any other value, with a message naming it. The caller decides what to
    /// do with it; [`init_from_env`] falls back to [`AccessLevel::Public`].
    pub fn from_env_value(value: Option<&str>) -> Result<Self, String> {
        let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(Self::Public);
        };
        match value.to_ascii_lowercase().as_str() {
            "public" => Ok(Self::Public),
            "admin" => Ok(Self::Admin),
            _ => Err(format!(
                "{ACCESS_ENV_VAR}={value:?} is neither \"public\" nor \"admin\""
            )),
        }
    }

    /// Whether this level allows the writes and the external calls.
    pub fn is_admin(self) -> bool {
        self == Self::Admin
    }

    /// Lowercase name, as written in [`ACCESS_ENV_VAR`].
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Admin => "admin",
        }
    }
}

/// HTTP status of a call refused by [`check_admin`].
pub const FORBIDDEN_STATUS: u16 = 403;

/// Refuses an admin-only call on a non-admin instance.
///
/// # Arguments
///
/// * `level` — the access level of the instance.
///
/// # Errors
///
/// A [`ServerFnError::ServerError`] carrying [`FORBIDDEN_STATUS`] when
/// `level` is not [`AccessLevel::Admin`]; Dioxus turns it into an HTTP 403.
pub fn check_admin(level: AccessLevel) -> Result<(), ServerFnError> {
    if level.is_admin() {
        Ok(())
    } else {
        Err(ServerFnError::ServerError {
            message: "this action is only available on the admin instance".to_string(),
            code: FORBIDDEN_STATUS,
            details: None,
        })
    }
}

/// Access level of this process, set once by [`init_from_env`].
#[cfg(feature = "server")]
static ACCESS_LEVEL: std::sync::OnceLock<AccessLevel> = std::sync::OnceLock::new();

/// Reads [`ACCESS_ENV_VAR`] and fixes the access level of this process.
/// Called once at startup, before the router serves anything; later calls
/// keep the first value.
///
/// An unknown value is logged and treated as [`AccessLevel::Public`].
///
/// # Returns
///
/// The level now in force.
#[cfg(feature = "server")]
pub fn init_from_env() -> AccessLevel {
    let raw = std::env::var(ACCESS_ENV_VAR).ok();
    let level = AccessLevel::from_env_value(raw.as_deref()).unwrap_or_else(|message| {
        tracing::warn!("{message}; starting as a public (read-only) instance");
        AccessLevel::Public
    });
    *ACCESS_LEVEL.get_or_init(|| level)
}

/// Access level of this process; [`AccessLevel::Public`] if
/// [`init_from_env`] has not run, so a forgotten initialization fails
/// closed.
#[cfg(feature = "server")]
pub fn current() -> AccessLevel {
    ACCESS_LEVEL.get().copied().unwrap_or_default()
}

/// Whether this process is the admin instance.
#[cfg(feature = "server")]
pub fn is_admin() -> bool {
    current().is_admin()
}

/// Guard opening every admin-only server function: [`check_admin`] on
/// [`current`].
///
/// # Errors
///
/// HTTP 403 on the public instance.
#[cfg(feature = "server")]
pub fn require_admin() -> Result<(), ServerFnError> {
    check_admin(current())
}

/// Access level of the instance serving the page, for the UI.
///
/// # Errors
///
/// Never on the server side; a transport error on the client.
#[server]
pub async fn get_access_level() -> Result<AccessLevel, ServerFnError> {
    Ok(current())
}

/// Server functions that write to the database, call the MPC or SkyBot
/// services, rebuild heavy server state, or show what admins did (the
/// submissions' ADES headers, the commands on trashed lineages). Each one
/// calls [`require_admin`] before anything else.
pub const ADMIN_SERVER_FNS: &[&str] = &[
    "check_mpc_submission_status",
    "enqueue_lineage_commands",
    "export_and_validate_ades",
    "get_submission_candidates",
    "get_submission_xml",
    "list_command_history",
    "list_lineage_commands",
    "list_pending_commands",
    "list_submissions",
    "refresh_snapshot",
    "refresh_submission_status",
    "request_kill_skybot_bulk_job",
    "start_bulk_cnd_check",
    "start_bulk_orbit_fit",
    "start_bulk_skybot_search",
    "start_cnd_search",
    "start_skybot_search",
];

/// Server functions open to the public instance: reads, and the orbit fit,
/// which only saves its result on the admin instance.
pub const PUBLIC_SERVER_FNS: &[&str] = &[
    "get_access_level",
    "get_alert_cutouts",
    "get_bulk_cnd_job_status",
    "get_bulk_orbit_fit_job_status",
    "get_class_counts",
    "get_cnd_job_status",
    "get_cross_match_status",
    "get_current_skybot_bulk_job_status",
    "get_homepage_orbit3d",
    "get_last_cnd_query",
    "get_last_skybot_query",
    "get_latest_fit_params",
    "get_latest_orbit_fit_result",
    "get_lineage_lifecycle",
    "get_lineage_observations",
    "get_lineage_orbit3d",
    "get_lineage_summary",
    "get_lsst_snr_map",
    "get_night_summary",
    "get_nights_overview",
    "get_orbit_fit_history",
    "get_orbit_fit_job_status",
    "get_planets_3d",
    "get_refresh_status",
    "get_skybot_job_status",
    "get_stats",
    "list_lineages",
    "list_night_lineages",
    "list_night_summaries",
    "list_trashed_lineages",
    "replay_kalman_branch",
    "start_orbit_fit",
];

/// Shared handle on the access level fetched by [`App`](crate::App), read
/// through [`use_access_level`].
#[derive(Clone, Copy)]
pub struct AccessContext(pub Resource<AccessLevel>);

/// Fetches the access level once and provides it to the whole component
/// tree. Called by the root component only.
pub fn use_provide_access_level() {
    let level = use_resource(|| async { get_access_level().await.unwrap_or_default() });
    use_context_provider(|| AccessContext(level));
}

/// Access level of the instance, as known by the UI: [`AccessLevel::Public`]
/// until the server has answered, so admin controls never flash on the
/// public instance.
pub fn use_access_level() -> AccessLevel {
    let AccessContext(level) = use_context::<AccessContext>();
    let level = *level.read();
    level.unwrap_or_default()
}

/// Router layout of the admin-only pages: renders the page on the admin
/// instance, a short notice on the public one. The pages' server functions
/// refuse public calls on their own; this only spares the visitor a page
/// whose every action would fail.
#[component]
pub fn AdminOnly() -> Element {
    if use_access_level().is_admin() {
        rsx! { Outlet::<crate::Route> {} }
    } else {
        rsx! {
            div { class: "flex-1 bg-base-200 flex items-center justify-center p-6",
                div { class: "card bg-base-100 shadow-sm max-w-md",
                    div { class: "card-body gap-3",
                        h2 { class: "card-title", "Admin only" }
                        p { class: "text-sm opacity-80",
                            "This page runs actions that write to the database or call external services. It is only available on the admin instance of the explorer."
                        }
                        Link {
                            to: crate::Route::NightsPage { night: None },
                            class: "btn btn-sm btn-outline self-start",
                            "← Back to home"
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_blank_value_is_public() {
        assert_eq!(AccessLevel::from_env_value(None), Ok(AccessLevel::Public));
        assert_eq!(
            AccessLevel::from_env_value(Some("  ")),
            Ok(AccessLevel::Public)
        );
    }

    #[test]
    fn known_values_parse_ignoring_case_and_whitespace() {
        assert_eq!(
            AccessLevel::from_env_value(Some("public")),
            Ok(AccessLevel::Public)
        );
        assert_eq!(
            AccessLevel::from_env_value(Some(" Admin\n")),
            Ok(AccessLevel::Admin)
        );
    }

    #[test]
    fn unknown_value_is_an_error() {
        let err = AccessLevel::from_env_value(Some("admn")).unwrap_err();
        assert!(err.contains("admn"));
    }

    #[test]
    fn as_str_round_trips() {
        for level in [AccessLevel::Public, AccessLevel::Admin] {
            assert_eq!(AccessLevel::from_env_value(Some(level.as_str())), Ok(level));
        }
    }

    #[test]
    fn check_admin_refuses_public_with_403() {
        match check_admin(AccessLevel::Public) {
            Err(ServerFnError::ServerError { code, .. }) => assert_eq!(code, FORBIDDEN_STATUS),
            other => panic!("expected a 403 server error, got {other:?}"),
        }
        assert!(check_admin(AccessLevel::Admin).is_ok());
    }

    #[test]
    fn server_fn_lists_are_disjoint() {
        for name in ADMIN_SERVER_FNS {
            assert!(
                !PUBLIC_SERVER_FNS.contains(name),
                "{name} is listed as both admin and public"
            );
        }
    }
}

/// Source scan holding every server function to its classification.
#[cfg(all(test, feature = "server"))]
mod classification_tests {
    use super::{ADMIN_SERVER_FNS, PUBLIC_SERVER_FNS};
    use std::path::Path;

    /// One `#[server]` function found in the sources: its name and the
    /// first statement of its body.
    struct ServerFn {
        name: String,
        first_statement: String,
        file: String,
    }

    /// Finds the `#[server]` functions of one source file (pure).
    ///
    /// # Arguments
    ///
    /// * `source` — the file's text.
    /// * `file` — its path, for the failure messages.
    fn server_fns_in(source: &str, file: &str) -> Vec<ServerFn> {
        let mut found = Vec::new();
        let mut rest = source;
        while let Some(at) = rest.find("\n#[server]") {
            rest = &rest[at + "\n#[server]".len()..];
            let Some(fn_at) = rest.find("fn ") else { break };
            let after_fn = &rest[fn_at + 3..];
            let name: String = after_fn
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let Some(body_at) = after_fn.find("{\n") else {
                break;
            };
            let first_statement = after_fn[body_at + 2..]
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty() && !line.starts_with("//"))
                .unwrap_or_default()
                .to_string();
            found.push(ServerFn {
                name,
                first_statement,
                file: file.to_string(),
            });
        }
        found
    }

    /// Every `.rs` file under `dir`, recursively.
    fn rust_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("readable source directory") {
            let path = entry.expect("readable directory entry").path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    fn all_server_fns() -> Vec<ServerFn> {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        files
            .iter()
            .flat_map(|path| {
                let source = std::fs::read_to_string(path).expect("readable source file");
                server_fns_in(&source, &path.display().to_string())
            })
            .collect()
    }

    #[test]
    fn scanner_reads_name_and_first_statement() {
        let source = "\n#[server]\npub async fn f(x: u8) -> Result<(), E> {\n    // note\n    crate::access::require_admin()?;\n    Ok(())\n}\n";
        let found = server_fns_in(source, "f.rs");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "f");
        assert_eq!(found[0].first_statement, "crate::access::require_admin()?;");
    }

    #[test]
    fn every_server_fn_is_classified() {
        let fns = all_server_fns();
        assert!(fns.len() >= ADMIN_SERVER_FNS.len() + PUBLIC_SERVER_FNS.len());
        for f in &fns {
            assert!(
                ADMIN_SERVER_FNS.contains(&f.name.as_str())
                    || PUBLIC_SERVER_FNS.contains(&f.name.as_str()),
                "server fn `{}` ({}) is in neither ADMIN_SERVER_FNS nor PUBLIC_SERVER_FNS",
                f.name,
                f.file
            );
        }
        for name in ADMIN_SERVER_FNS.iter().chain(PUBLIC_SERVER_FNS) {
            assert!(
                fns.iter().any(|f| f.name == *name),
                "`{name}` is classified but no #[server] fn has that name"
            );
        }
    }

    #[test]
    fn every_admin_server_fn_starts_with_require_admin() {
        for f in all_server_fns() {
            if ADMIN_SERVER_FNS.contains(&f.name.as_str()) {
                assert_eq!(
                    f.first_statement, "crate::access::require_admin()?;",
                    "admin server fn `{}` ({}) must start with `crate::access::require_admin()?;`",
                    f.name, f.file
                );
            }
        }
    }
}
