//! Reverse search against a real Postgres, on the schema `fink-fat-sql`
//! creates (migrations + trajectory tables), so the queries are checked
//! against the columns and constraints the writers actually produce.
//!
//! The searched key is `observations.object_id`: the identifier **Fink**
//! indexes its alerts by (ZTF `objectId`, LSST `diaObjectId`), never the
//! source identifier `id` (`candid` / `diaSourceId`). A moving object
//! usually spans several LSST `DiaObject`s (one per night), each of which
//! finds the lineage.
//!
//! # Database
//!
//! The server of `$DATABASE_URL` (default: the repo's docker-compose `db`
//! service, as the root crate's tests). A dedicated database,
//! [`TEST_DATABASE`], is recreated once per test binary, so neither the
//! development database nor the root crate's test database is touched.
//! Each test seeds its own disjoint ids (see [`Ids`]), so the tests can run
//! in parallel on it.

use std::sync::OnceLock;

use fink_fat_ades::survey::Survey;
use sqlx::PgPool;

use super::{fetch_lineages_for_object, fetch_lineages_for_objects, MAX_BATCH_SIZE};
use crate::api::error::ApiError;
use crate::api::types::{BatchReverseSearchResponse, LineageMatch};

/// Default server: the `db` service of the repo's `docker-compose.yml`.
const DEFAULT_DATABASE_URL: &str = "postgres://finkfat:finkfat@localhost:5432/finkfat_test";

/// Database recreated for these tests.
const TEST_DATABASE: &str = "fink_fat_explorer_reverse_search_test";

/// URL of [`TEST_DATABASE`], recreated with the full schema on first use.
///
/// Synchronous on purpose, and called outside any async runtime: the
/// `postgres` client `fink-fat-sql` uses runs its own runtime.
fn test_database_url() -> &'static str {
    static URL: OnceLock<String> = OnceLock::new();
    URL.get_or_init(|| {
        let server =
            std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_DATABASE_URL.to_string());
        let mut admin = postgres::Client::connect(&server, postgres::NoTls).unwrap_or_else(|e| {
            panic!("connect to {server}: {e} (is `docker compose up -d db` running?)")
        });
        // Two separate statements: several statements in one simple query
        // run as an implicit transaction block, where Postgres refuses
        // `DROP DATABASE` / `CREATE DATABASE`.
        admin
            .batch_execute(&format!(
                "DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)"
            ))
            .expect("drop the test database");
        admin
            .batch_execute(&format!("CREATE DATABASE {TEST_DATABASE}"))
            .expect("create the test database");
        let mut config: postgres::Config = server.parse().expect("DATABASE_URL");
        config.dbname(TEST_DATABASE);
        let mut client = config
            .connect(postgres::NoTls)
            .expect("connect to the test database");
        fink_fat_sql::schema::prepare_schema(&mut client).expect("create the schema");

        let (base, query) = match server.split_once('?') {
            Some((base, query)) => (base, format!("?{query}")),
            None => (server.as_str(), String::new()),
        };
        let (server_root, _) = base.rsplit_once('/').expect("DATABASE_URL has a database");
        format!("{server_root}/{TEST_DATABASE}{query}")
    })
}

/// Run `test` against a fresh pool on [`TEST_DATABASE`], in its own runtime
/// (after the synchronous schema set-up).
fn with_pool<F, Fut>(test: F)
where
    F: FnOnce(PgPool) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let url = test_database_url();
    tokio::runtime::Runtime::new()
        .expect("runtime")
        .block_on(async {
            let pool = PgPool::connect(url).await.expect("pool");
            test(pool).await;
        });
}

/// Disjoint id ranges per test: `base` + small offsets for observations,
/// branches and lineages, and an object-id prefix.
struct Ids {
    base: i64,
}

impl Ids {
    fn obs(&self, n: i64) -> i64 {
        self.base + n
    }
    fn branch(&self, n: i64) -> i64 {
        self.base + 100 + n
    }
    fn lineage(&self, n: i64) -> i64 {
        self.base + 200 + n
    }
    fn designation(&self, n: i64) -> String {
        format!("L{}", self.lineage(n))
    }
    /// An LSST `diaObjectId`, as stored (text), distinct from every
    /// observation id of the test.
    fn object(&self, n: i64) -> String {
        (self.base + 900_000 + n).to_string()
    }
}

/// Insert one observation: `id` is the source, `object_id` the Fink object.
async fn observation(pool: &PgPool, id: i64, object_id: &str, survey: Survey) {
    sqlx::query(
        "INSERT INTO observations (id, night_id, object_id, magnitude, mag_err, filter, \
         mpc_code_obs, ra, ra_err, dec, dec_err, mjd_tt, survey) \
         VALUES ($1, 61000, $2, 20, 0.1, 2, $3, 1, 0, 0, 0, 61000.1, $4)",
    )
    .bind(id)
    .bind(object_id)
    .bind(survey.mpc_code())
    .bind(survey.as_str())
    .execute(pool)
    .await
    .expect("insert observation");
}

/// Insert one branch of lineage `lineage_id` and its track `obs_ids`.
async fn branch(
    pool: &PgPool,
    branch_id: i64,
    lineage_id: i64,
    lineage_designation: &str,
    cumulative_llr: f64,
    obs_ids: &[i64],
) {
    sqlx::query(
        "INSERT INTO branches (branch_id, lineage_id, parent_branch_id, ancestor_at_scan_horizon, \
         ancestor_creation_step, last_real_update_step, n_real_updates, cumulative_llr, \
         lineage_designation, designation, arc_length_days, n_nights, \
         median_inter_night_dt_days, n_observations, well_sampled_nights) \
         VALUES ($1, $2, $1, $1, 0, 0, $3, $4, $5, $5 || '_' || $1, 1.0, 1, NULL, $3, 0)",
    )
    .bind(branch_id)
    .bind(lineage_id)
    .bind(obs_ids.len() as i64)
    .bind(cumulative_llr)
    .bind(lineage_designation)
    .execute(pool)
    .await
    .expect("insert branch");
    for (position, obs_id) in obs_ids.iter().enumerate() {
        sqlx::query(
            "INSERT INTO branch_observations (branch_id, position, obs_id) VALUES ($1, $2, $3)",
        )
        .bind(branch_id)
        .bind(position as i32)
        .bind(obs_id)
        .execute(pool)
        .await
        .expect("insert branch observation");
    }
}

/// A lineage tracked over two nights of LSST: night 1 is `DiaObject` 1
/// (two sources), night 2 is `DiaObject` 2 (one source). Two branches; the
/// second, with the higher LLR, holds only night 1.
async fn seed_two_night_lineage(pool: &PgPool, ids: &Ids) {
    observation(pool, ids.obs(1), &ids.object(1), Survey::Lsst).await;
    observation(pool, ids.obs(2), &ids.object(1), Survey::Lsst).await;
    observation(pool, ids.obs(3), &ids.object(2), Survey::Lsst).await;
    let lineage = ids.designation(1);
    branch(
        pool,
        ids.branch(1),
        ids.lineage(1),
        &lineage,
        5.0,
        &[ids.obs(1), ids.obs(2), ids.obs(3)],
    )
    .await;
    branch(
        pool,
        ids.branch(2),
        ids.lineage(1),
        &lineage,
        9.0,
        &[ids.obs(1), ids.obs(2)],
    )
    .await;
}

fn single_lineage(ids: &Ids, matching: Vec<i64>) -> Vec<LineageMatch> {
    vec![LineageMatch {
        lineage_id: ids.lineage(1),
        lineage_designation: ids.designation(1),
        best_branch_id: ids.branch(2),
        matching_branch_ids: matching,
        url: format!("/lineage/{}", ids.designation(1)),
    }]
}

#[test]
fn each_nightly_dia_object_finds_the_lineage() {
    with_pool(|pool| async move {
        let ids = Ids { base: 1_000_000 };
        seed_two_night_lineage(&pool, &ids).await;

        let night_1 = fetch_lineages_for_object(&pool, &ids.object(1))
            .await
            .unwrap();
        assert_eq!(night_1.object_id, ids.object(1));
        assert_eq!(
            night_1.lineages,
            single_lineage(&ids, vec![ids.branch(1), ids.branch(2)]),
            "both branches hold night 1; the best is the highest LLR"
        );

        let night_2 = fetch_lineages_for_object(&pool, &ids.object(2))
            .await
            .unwrap();
        assert_eq!(
            night_2.lineages,
            single_lineage(&ids, vec![ids.branch(1)]),
            "the best branch of the lineage need not contain the object"
        );
    });
}

/// The source identifier (`diaSourceId`) is not a search key: Fink, and
/// so the API, index alerts by object.
#[test]
fn a_dia_source_id_is_not_a_search_key() {
    with_pool(|pool| async move {
        let ids = Ids { base: 2_000_000 };
        seed_two_night_lineage(&pool, &ids).await;

        let source_id = ids.obs(1).to_string();
        assert!(matches!(
            fetch_lineages_for_object(&pool, &source_id).await,
            Err(ApiError::NotFound(id)) if id == source_id
        ));
    });
}

#[test]
fn an_object_shared_by_two_lineages_lists_both_in_lineage_order() {
    with_pool(|pool| async move {
        let ids = Ids { base: 3_000_000 };
        observation(&pool, ids.obs(1), &ids.object(1), Survey::Lsst).await;
        observation(&pool, ids.obs(2), &ids.object(1), Survey::Lsst).await;
        // Inserted in reverse lineage order on purpose.
        branch(
            &pool,
            ids.branch(2),
            ids.lineage(2),
            &ids.designation(2),
            1.0,
            &[ids.obs(2)],
        )
        .await;
        branch(
            &pool,
            ids.branch(1),
            ids.lineage(1),
            &ids.designation(1),
            1.0,
            &[ids.obs(1)],
        )
        .await;

        let found = fetch_lineages_for_object(&pool, &ids.object(1))
            .await
            .unwrap();
        let lineages: Vec<(i64, Vec<i64>)> = found
            .lineages
            .iter()
            .map(|m| (m.lineage_id, m.matching_branch_ids.clone()))
            .collect();
        assert_eq!(
            lineages,
            vec![
                (ids.lineage(1), vec![ids.branch(1)]),
                (ids.lineage(2), vec![ids.branch(2)])
            ]
        );
    });
}

/// An object stored in `observations` but in no branch: known (200), with
/// no lineage — not a 404.
#[test]
fn a_known_object_in_no_lineage_has_an_empty_answer() {
    with_pool(|pool| async move {
        let ids = Ids { base: 4_000_000 };
        observation(&pool, ids.obs(1), &ids.object(1), Survey::Lsst).await;

        let found = fetch_lineages_for_object(&pool, &ids.object(1))
            .await
            .unwrap();
        assert!(found.lineages.is_empty());
    });
}

/// `NaN`/`±Infinity` LLRs count as 0, and equal LLRs resolve to the lowest
/// `branch_id` — the answer never depends on row order.
#[test]
fn the_best_branch_is_deterministic() {
    with_pool(|pool| async move {
        let ids = Ids { base: 5_000_000 };
        observation(&pool, ids.obs(1), &ids.object(1), Survey::Lsst).await;
        let lineage = ids.designation(1);
        let track = [ids.obs(1)];
        branch(&pool, ids.branch(3), ids.lineage(1), &lineage, 2.0, &track).await;
        branch(
            &pool,
            ids.branch(1),
            ids.lineage(1),
            &lineage,
            f64::INFINITY,
            &track,
        )
        .await;
        branch(&pool, ids.branch(2), ids.lineage(1), &lineage, 2.0, &track).await;
        branch(
            &pool,
            ids.branch(4),
            ids.lineage(1),
            &lineage,
            f64::NAN,
            &track,
        )
        .await;

        let found = fetch_lineages_for_object(&pool, &ids.object(1))
            .await
            .unwrap();
        assert_eq!(found.lineages.len(), 1);
        assert_eq!(
            found.lineages[0].best_branch_id,
            ids.branch(2),
            "LLR 2.0 beats Infinity (counted as 0); tie broken by lowest branch_id"
        );
    });
}

/// ZTF rows are searched by their `objectId` the same way.
#[test]
fn a_ztf_object_id_finds_its_lineage() {
    with_pool(|pool| async move {
        let ids = Ids { base: 6_000_000 };
        let ztf_object = format!("ZTF26aa{}", ids.base);
        observation(&pool, ids.obs(1), &ztf_object, Survey::Ztf).await;
        branch(
            &pool,
            ids.branch(1),
            ids.lineage(1),
            &ids.designation(1),
            1.0,
            &[ids.obs(1)],
        )
        .await;

        let found = fetch_lineages_for_object(&pool, &ztf_object).await.unwrap();
        assert_eq!(found.lineages[0].lineage_designation, ids.designation(1));
    });
}

/// The batch keeps the request order, drops duplicates, and lists unknown
/// identifiers apart instead of failing.
#[test]
fn a_batch_mixes_known_and_unknown_objects_in_request_order() {
    with_pool(|pool| async move {
        let ids = Ids { base: 7_000_000 };
        seed_two_night_lineage(&pool, &ids).await;
        let unknown = ids.object(99);
        let source_id = ids.obs(1).to_string();

        let response = fetch_lineages_for_objects(
            &pool,
            vec![
                ids.object(2),
                unknown.clone(),
                ids.object(1),
                ids.object(2),
                source_id.clone(),
            ],
        )
        .await
        .unwrap();

        let BatchReverseSearchResponse {
            results,
            unknown_object_ids,
        } = response;
        let found: Vec<&str> = results.iter().map(|r| r.object_id.as_str()).collect();
        assert_eq!(found, vec![ids.object(2), ids.object(1)]);
        assert_eq!(unknown_object_ids, vec![unknown, source_id]);
        assert_eq!(
            results[1].lineages,
            single_lineage(&ids, vec![ids.branch(1), ids.branch(2)])
        );
    });
}

#[test]
fn an_empty_or_oversized_batch_is_a_bad_request() {
    with_pool(|pool| async move {
        assert!(matches!(
            fetch_lineages_for_objects(&pool, Vec::new()).await,
            Err(ApiError::BadRequest(_))
        ));
        let too_many: Vec<String> = (0..=MAX_BATCH_SIZE).map(|i| format!("x{i}")).collect();
        assert!(matches!(
            fetch_lineages_for_objects(&pool, too_many).await,
            Err(ApiError::BadRequest(_))
        ));
        // Duplicates count once: MAX_BATCH_SIZE copies of one id are fine.
        let repeated = vec!["x".to_string(); MAX_BATCH_SIZE + 1];
        assert!(fetch_lineages_for_objects(&pool, repeated).await.is_ok());
    });
}
