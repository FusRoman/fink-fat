pub mod access;
pub mod ades;
pub mod api;
pub mod api_docs;
pub mod best_orbit;
pub mod bulk_cnd;
pub mod bulk_cnd_page;
pub mod bulk_orbit_fit;
pub mod bulk_orbit_fit_page;
pub mod bulk_skybot;
pub mod bulk_skybot_page;
pub mod clipboard;
pub mod cnd_search;
pub mod cross_match_dashboard;
pub mod cross_match_status;
pub mod fit_pipeline;
pub mod footer;
pub mod format_epoch;
mod help_popover;
pub mod homepage;
pub mod keyset;
pub mod lineage_page;
pub mod lsst_band;
pub mod nights;
pub mod orbit3d;
pub mod orbit_fit;
pub mod orbit_fit_page;
#[cfg(feature = "server")]
pub mod rate_limit;
pub mod shell;
pub mod skybot_search;
pub mod submission_dashboard;
pub mod submitter_config_form;
pub mod survey;
/// A dedicated Postgres database for the tests that need one.
#[cfg(all(test, feature = "server"))]
mod test_database;
pub mod trash;

use dioxus::prelude::*;

#[cfg(feature = "server")]
use sqlx::postgres::PgPoolOptions;
#[cfg(feature = "server")]
use sqlx::PgPool;
#[cfg(feature = "server")]
use std::collections::HashMap;
#[cfg(feature = "server")]
use std::sync::atomic::{AtomicBool, AtomicU64};
#[cfg(feature = "server")]
use std::sync::Mutex;
#[cfg(feature = "server")]
use tokio::sync::OnceCell;

use crate::access::AdminOnly;
use crate::api_docs::ApiDocsPage;
use crate::bulk_cnd_page::BulkCndPage;
use crate::bulk_orbit_fit_page::BulkOrbitFitPage;
use crate::bulk_skybot_page::BulkSkybotPage;
use crate::cross_match_dashboard::CrossMatchDashboardPage;
use crate::homepage::{LineagesPage, Orbit3DPage, PopulationPage, PopulationShell};
use crate::lineage_page::LineagePage;
use crate::nights::page::NightsPage;
use crate::orbit_fit_page::OrbitFitPage;
use crate::shell::AppShell;
use crate::submission_dashboard::SubmissionDashboardPage;
use crate::trash::page::TrashPage;

/// Platform-agnostic async sleep, for the app's polling loops (orbit fit job
/// status, homepage snapshot warm-up, search debounce).
pub async fn sleep_ms(ms: u64) {
    #[cfg(target_arch = "wasm32")]
    {
        gloo_timers::future::TimeoutFuture::new(ms as u32).await;
    }
    // `tokio` is only pulled in behind the `server` feature (it doesn't
    // build for wasm32) — this branch only exists for native builds that
    // also enable `server` (i.e. `dx serve` running the SSR/liveview
    // server). A native build with neither `wasm32` nor `server` has no
    // client to poll from, so there's nothing useful to sleep for.
    #[cfg(all(not(target_arch = "wasm32"), feature = "server"))]
    {
        tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
    }
    #[cfg(all(not(target_arch = "wasm32"), not(feature = "server")))]
    {
        let _ = ms;
    }
}

#[cfg(feature = "server")]
static DB_POOL: OnceCell<PgPool> = OnceCell::const_new();

#[cfg(feature = "server")]
async fn get_pool() -> &'static PgPool {
    DB_POOL
        .get_or_init(|| async {
            dotenvy::dotenv().ok();

            let database_url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");

            // The homepage snapshot rebuild can hold a connection for a long
            // time on a large instance; five would let it starve the lineage
            // page, which fires three concurrent queries per mount.
            PgPoolOptions::new()
                .max_connections(16)
                .acquire_timeout(std::time::Duration::from_secs(30))
                .connect(&database_url)
                .await
                .expect("Failed to connect to Postgres")
        })
        .await
}

/// Shared client for outbound calls to the Fink broker's REST API (alert
/// cutouts, per-object source metadata) — reused across requests rather than
/// building a new one per call, per `reqwest`'s own recommendation.
#[cfg(feature = "server")]
static HTTP_CLIENT: OnceCell<reqwest::Client> = OnceCell::const_new();

#[cfg(feature = "server")]
async fn get_http_client() -> &'static reqwest::Client {
    HTTP_CLIENT
        .get_or_init(|| async { reqwest::Client::new() })
        .await
}

/// The engine's full validated configuration (same `config/engine_config.yaml`
/// shape the main pipeline loads), read once from `KALMAN_CONFIG_PATH`. The
/// lineage replay needs more than just the Kalman tuning from this file —
/// it also needs `seeding_grid_config`/`kfbank_config`/`advance_params` to
/// replicate the production multi-hypothesis bank rather than a single
/// circular-orbit guess — so the whole `EngineConfig` is cached here instead
/// of discarding everything but the derived `KalmanContext`. The path is
/// required; there is no hard-coded fallback.
#[cfg(feature = "server")]
static ENGINE_CONFIG: OnceCell<fink_fat_engine::engine_config::EngineConfig> =
    OnceCell::const_new();

#[cfg(feature = "server")]
async fn get_engine_config() -> &'static fink_fat_engine::engine_config::EngineConfig {
    ENGINE_CONFIG
        .get_or_init(|| async {
            dotenvy::dotenv().ok();

            let config_path =
                std::env::var("KALMAN_CONFIG_PATH").expect("KALMAN_CONFIG_PATH must be set");

            tokio::task::spawn_blocking(move || {
                fink_fat_io::config::load_engine_config(camino::Utf8Path::new(&config_path))
                    .expect("failed to load/validate KALMAN_CONFIG_PATH")
            })
            .await
            .expect("EngineConfig load task panicked")
        })
        .await
}

/// Shared Kalman filter runtime (JPL ephemeris + UT1 provider, expensive to
/// load) derived from [`get_engine_config`], used by every hypothesis in the
/// lineage replay's bank.
#[cfg(feature = "server")]
static KALMAN_CONTEXT: OnceCell<fink_fat_engine::engine_config::kalman_context::KalmanContext> =
    OnceCell::const_new();

#[cfg(feature = "server")]
async fn get_kalman_context(
) -> &'static fink_fat_engine::engine_config::kalman_context::KalmanContext {
    KALMAN_CONTEXT
        .get_or_init(|| async {
            let engine_config = get_engine_config().await;
            tokio::task::spawn_blocking(|| {
                fink_fat_io::ephem::build_kalman_context(&engine_config.kalman_shared_context)
                    .expect("failed to load the ephemeris or the UT1 data")
            })
            .await
            .expect("KalmanContext build task panicked")
        })
        .await
}

/// MPC observatory code -> `Observer` lookup table, fetched once at
/// startup. Resolved explicitly here (rather than relying on
/// `photom::ObsDataset`'s own lazy per-lookup MPC-catalogue fetch) so a
/// resolution failure surfaces as a clear panic/log at startup instead of a
/// confusing `ObserverIdIsNone` deep inside a replay.
#[cfg(feature = "server")]
static OBSERVATORIES: OnceCell<photom::observer::mpc::MpcCodeObs> = OnceCell::const_new();

#[cfg(feature = "server")]
async fn get_observatories() -> &'static photom::observer::mpc::MpcCodeObs {
    OBSERVATORIES
        .get_or_init(|| async {
            tokio::task::spawn_blocking(|| {
                photom::observer::mpc::init_observatories(&Default::default())
            })
            .await
            .expect("observatory lookup task panicked")
            .expect("failed to fetch/parse the MPC observatory list")
        })
        .await
}

/// In-memory registry of in-flight/completed orbit fit jobs (see
/// `orbit_fit::run::start_orbit_fit`). Job status/logs don't need to survive
/// a server restart — only the final successful result is persisted, into
/// the `orbit_fits` Postgres table — so a plain in-memory map is enough,
/// unlike `DB_POOL`/`KALMAN_CONTEXT` which cache expensive-to-build state.
#[cfg(feature = "server")]
static ORBIT_FIT_JOBS: OnceCell<Mutex<HashMap<u64, crate::orbit_fit::OrbitFitJob>>> =
    OnceCell::const_new();

#[cfg(feature = "server")]
static NEXT_ORBIT_FIT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "server")]
async fn get_orbit_fit_jobs() -> &'static Mutex<HashMap<u64, crate::orbit_fit::OrbitFitJob>> {
    ORBIT_FIT_JOBS
        .get_or_init(|| async { Mutex::new(HashMap::new()) })
        .await
}

/// In-memory registry of in-flight/completed bulk orbit fit jobs (see
/// `bulk_orbit_fit::run::start_bulk_orbit_fit`) — same rationale as
/// `ORBIT_FIT_JOBS` above, just for the bulk fit's own job/payload shape.
#[cfg(feature = "server")]
static BULK_ORBIT_FIT_JOBS: OnceCell<Mutex<HashMap<u64, crate::bulk_orbit_fit::BulkOrbitFitJob>>> =
    OnceCell::const_new();

#[cfg(feature = "server")]
static NEXT_BULK_ORBIT_FIT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// Only one bulk fit runs at a time — it's a long, CPU-heavy job over every
/// eligible branch, so a second concurrent run would just contend for the
/// same cores/DB connections for no benefit.
#[cfg(feature = "server")]
static BULK_ORBIT_FIT_RUNNING: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "server")]
async fn get_bulk_orbit_fit_jobs(
) -> &'static Mutex<HashMap<u64, crate::bulk_orbit_fit::BulkOrbitFitJob>> {
    BULK_ORBIT_FIT_JOBS
        .get_or_init(|| async { Mutex::new(HashMap::new()) })
        .await
}

/// In-memory registry of in-flight/completed Skybot search jobs (see
/// `skybot_search::run::start_skybot_search`) — same rationale as
/// `ORBIT_FIT_JOBS` above; nothing here needs to survive a restart since a
/// job's hits only matter to the lineage page currently displaying them.
#[cfg(feature = "server")]
static SKYBOT_JOBS: OnceCell<Mutex<HashMap<u64, crate::skybot_search::SkybotJob>>> =
    OnceCell::const_new();

#[cfg(feature = "server")]
static NEXT_SKYBOT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "server")]
async fn get_skybot_jobs() -> &'static Mutex<HashMap<u64, crate::skybot_search::SkybotJob>> {
    SKYBOT_JOBS
        .get_or_init(|| async { Mutex::new(HashMap::new()) })
        .await
}

/// In-memory registry of in-flight/completed CND search jobs (see
/// `cnd_search::run::start_cnd_search`) — same rationale as `SKYBOT_JOBS`
/// above.
#[cfg(feature = "server")]
static CND_JOBS: OnceCell<Mutex<HashMap<u64, crate::cnd_search::CndJob>>> = OnceCell::const_new();

#[cfg(feature = "server")]
static NEXT_CND_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "server")]
async fn get_cnd_jobs() -> &'static Mutex<HashMap<u64, crate::cnd_search::CndJob>> {
    CND_JOBS
        .get_or_init(|| async { Mutex::new(HashMap::new()) })
        .await
}

/// In-memory registry of in-flight/completed bulk CND jobs (see
/// `bulk_cnd::run::start_bulk_cnd_check`) — same rationale as
/// `BULK_ORBIT_FIT_JOBS` above, including its own independent
/// single-run guard (`BULK_CND_RUNNING`): a bulk CND check and a bulk orbit
/// fit don't contend for the same resource, so they're allowed to run
/// concurrently — only two *bulk CND* checks can't overlap.
#[cfg(feature = "server")]
static BULK_CND_JOBS: OnceCell<Mutex<HashMap<u64, crate::bulk_cnd::BulkCndJob>>> =
    OnceCell::const_new();

#[cfg(feature = "server")]
static NEXT_BULK_CND_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "server")]
static BULK_CND_RUNNING: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "server")]
async fn get_bulk_cnd_jobs() -> &'static Mutex<HashMap<u64, crate::bulk_cnd::BulkCndJob>> {
    BULK_CND_JOBS
        .get_or_init(|| async { Mutex::new(HashMap::new()) })
        .await
}

use route::Route;

/// The application's routes, in a module of their own for one lint.
///
/// From Rust 1.100, `unreachable_code` fires inside the code
/// `#[derive(Routable)]` generates (dioxus-router-macro 0.7.10). The derive
/// emits separate `impl` items, which an `#[allow]` on the enum does not
/// cover; a module-level allow does, and keeps the lint active everywhere
/// else. Drop the module once dioxus fixes its macro.
mod route {
    #![allow(unreachable_code, reason = "code generated by #[derive(Routable)]")]

    use super::*;

    #[derive(Clone, Debug, PartialEq, Routable)]
    #[rustfmt::skip]
    #[allow(clippy::enum_variant_names, reason = "each variant is named after its page component")]
    pub(crate) enum Route {
        // Every page sits under the navbar.
        #[layout(AppShell)]
            #[route("/?:night")]
            NightsPage { night: Option<i64> },

            // The population views share their filters and data.
            #[layout(PopulationShell)]
                #[route("/population")]
                PopulationPage {},

                #[route("/population/3d")]
                Orbit3DPage {},

                #[route("/lineages?:search")]
                LineagesPage { search: String },
            #[end_layout]

            #[route("/trash")]
            TrashPage {},

            #[route("/lineage/:lineage_id")]
            LineagePage { lineage_id: String },

            #[route("/lineage/:lineage_id/fit")]
            OrbitFitPage { lineage_id: String },

            #[route("/cross-match")]
            CrossMatchDashboardPage {},

            // Pages whose every action needs the admin instance.
            #[layout(AdminOnly)]
                #[route("/bulk-fit")]
                BulkOrbitFitPage {},

                #[route("/bulk-cnd")]
                BulkCndPage {},

                #[route("/bulk-skybot")]
                BulkSkybotPage {},

                #[route("/submission")]
                SubmissionDashboardPage {},
            #[end_layout]

            #[route("/api-docs")]
            ApiDocsPage {},
        // `AppShell` closes here: an attribute cannot end an enum.
    }
}

/// Compression level applied to every response. Each algorithm's own
/// default is tuned for static assets compressed once, not per request:
/// brotli's is its slowest setting (11), which on the multi-megabyte (a, e)
/// population payload costs seconds of CPU per page load. Level 4 keeps
/// brotli and zstd within a few percent of their best ratio at a fraction of
/// that cost, and is close to gzip's own default.
#[cfg(feature = "server")]
const RESPONSE_COMPRESSION_LEVEL: i32 = 4;

/// Server entry point: the standard Dioxus fullstack router (SSR, server
/// functions, static assets), plus the homepage's population series route,
/// behind HTTP response compression. Responses are compressed according to
/// the client's `Accept-Encoding`; static assets already served with a
/// precompressed `Content-Encoding` are left untouched.
///
/// The homepage snapshot starts building as soon as the server is up (see
/// [`homepage::snapshot_refresh::start_background_refresh`]), so the first
/// visitor does not wait for it.
///
/// The access level ([`access::init_from_env`]) is fixed before anything is
/// served. The public instance puts every route under the per-client rate
/// limit ([`rate_limit::limit`]); the admin instance instead reconciles the
/// bulk Skybot jobs a previous process left running, a write the public
/// instance's database role could not make.
#[cfg(feature = "server")]
fn main() {
    use tower_http::compression::{CompressionLayer, CompressionLevel};

    dioxus::serve(|| async move {
        // Inside the callback, so the logger `dioxus::serve` sets up is
        // already there to report an invalid value; later calls (dev
        // hot-patches) keep the first level.
        dotenvy::dotenv().ok();
        let access = crate::access::init_from_env();
        tracing::info!("explorer access level: {}", access.as_str());
        crate::homepage::snapshot_refresh::start_background_refresh();
        let mut router = crate::homepage::series_route::register(dioxus::server::router(App));
        if access.is_admin() {
            tokio::spawn(crate::bulk_skybot::run::reconcile_stale_skybot_bulk_jobs());
        } else {
            router = crate::rate_limit::limit(router);
        }
        let router = router.layer(
            CompressionLayer::new().quality(CompressionLevel::Precise(RESPONSE_COMPRESSION_LEVEL)),
        );
        Ok(router)
    });
}

/// Client entry point (wasm), and any build without the `server` feature.
#[cfg(not(feature = "server"))]
fn main() {
    dioxus::launch(App);
}

/// The app's root component, mounted once regardless of route.
///
/// Every page renders its own `min-h-screen` root inside `Router` — this
/// wrapper adds the one piece of chrome shared by all of them: the
/// site-wide [`footer::Footer`]. The `flex-1` div around `Router` is what
/// makes it a proper sticky footer: a page shorter than the viewport still
/// pushes the footer to the bottom, while a taller page's own content
/// scrolls normally with the footer following at the true end of the page.
///
/// It also fetches the instance's access level once and provides it to every
/// page (see [`access::use_access_level`]).
#[component]
fn App() -> Element {
    access::use_provide_access_level();

    rsx! {
        document::Stylesheet { href: asset!("/assets/main.css") }
        // The footer's tagline uses this geometric, sci-fi/space-observatory
        // style font — loaded once, here, rather than per-component, same
        // as the main stylesheet above.
        document::Link {
            rel: "stylesheet",
            href: "https://fonts.googleapis.com/css2?family=Orbitron:wght@500..700&display=swap",
        }

        div { class: "min-h-screen flex flex-col",
            div { class: "flex-1 flex flex-col", Router::<Route> {} }
            footer::Footer {}
        }
    }
}
