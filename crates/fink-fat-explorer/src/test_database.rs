//! A dedicated Postgres database per test module, for the explorer's tests
//! that run its queries against the schema the writers actually produce.
//!
//! The server is the one of `$DATABASE_URL`, by default the repo's
//! docker-compose `db` service, as for the root crate's tests. Each test
//! module recreates a database of its own name on it, so neither the
//! development database nor the root crate's test database is touched.

/// Default server: the `db` service of the repo's `docker-compose.yml`.
const DEFAULT_DATABASE_URL: &str = "postgres://finkfat:finkfat@localhost:5432/finkfat_test";

/// Drop and recreate database `name` on the test server, with the whole
/// schema ([`fink_fat_sql::schema::migrate`]).
///
/// Synchronous on purpose, and to be called outside any async runtime: the
/// `postgres` client `fink-fat-sql` uses runs its own runtime.
///
/// # Arguments
/// * `name` – The database, a plain identifier unique to the calling module.
///
/// # Returns
/// The URL of the recreated database.
///
/// # Panics
/// When the server is unreachable, or the database cannot be recreated or
/// migrated.
pub(crate) fn recreate(name: &str) -> String {
    let server = std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_DATABASE_URL.to_string());
    let mut admin = postgres::Client::connect(&server, postgres::NoTls).unwrap_or_else(|e| {
        panic!("connect to {server}: {e} (is `docker compose up -d db` running?)")
    });
    // Two separate statements: several statements in one simple query run
    // as an implicit transaction block, where Postgres refuses `DROP
    // DATABASE` / `CREATE DATABASE`.
    admin
        .batch_execute(&format!("DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        .expect("drop the test database");
    admin
        .batch_execute(&format!("CREATE DATABASE {name}"))
        .expect("create the test database");
    let mut config: postgres::Config = server.parse().expect("DATABASE_URL");
    config.dbname(name);
    let mut client = config
        .connect(postgres::NoTls)
        .expect("connect to the test database");
    fink_fat_sql::schema::migrate(&mut client).expect("create the schema");

    let (base, query) = match server.split_once('?') {
        Some((base, query)) => (base, format!("?{query}")),
        None => (server.as_str(), String::new()),
    };
    let (server_root, _) = base.rsplit_once('/').expect("DATABASE_URL has a database");
    format!("{server_root}/{name}{query}")
}
