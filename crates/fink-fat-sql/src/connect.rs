//! [`connect`]: the one place this workspace's writers open a Postgres
//! connection.

use std::time::Duration;

use postgres::{Client, Config, NoTls};

/// Opens a connection, without TLS (see the [crate doc](crate#conventions)).
///
/// # Arguments
///
/// * `database_url` — Postgres connection string. It may embed a password:
///   never log it.
/// * `timeout` — give up connecting after this long; `None` leaves the
///   driver's default (or the URL's own `connect_timeout`).
///
/// # Errors
///
/// An invalid URL, or an unreachable or refusing server.
pub fn connect(database_url: &str, timeout: Option<Duration>) -> Result<Client, postgres::Error> {
    let mut config: Config = database_url.parse()?;
    if let Some(timeout) = timeout {
        config.connect_timeout(timeout);
    }
    config.connect(NoTls)
}
