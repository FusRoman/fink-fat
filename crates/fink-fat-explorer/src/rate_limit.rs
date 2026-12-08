//! Per-client request rate limit of the public instance.
//!
//! The public explorer sits behind Caddy, so every connection comes from the
//! proxy and the peer address cannot tell clients apart. Caddy writes the
//! client address into `X-Forwarded-For`; it discards that header when a
//! client sends it, so it cannot be forged from outside. The limit is keyed
//! on its last entry, the address Caddy itself saw. A request without the
//! header (direct access, local development) falls in one shared bucket.
//!
//! The admin instance is not limited: only trusted users reach it, through
//! an SSH tunnel.

use std::net::IpAddr;
use std::time::Duration;

use dioxus::server::axum::http::{HeaderMap, Request};
use dioxus::server::axum::Router;
use tower_governor::governor::GovernorConfigBuilder;
use tower_governor::key_extractor::KeyExtractor;
use tower_governor::{GovernorError, GovernorLayer};

/// Requests one client may send in a burst. A page load fetches the
/// application bundle, its assets and a few server functions at once — a
/// lineage page about twenty requests — so the burst covers several page
/// loads in a row.
pub const BURST_SIZE: u32 = 120;

/// Time to earn back one request of the burst: four requests per second
/// sustained, above the polling of a running job (two per second).
pub const REPLENISH_INTERVAL: Duration = Duration::from_millis(250);

/// How often the limiter forgets the clients whose bucket is full again, so
/// its memory does not grow with every address ever seen.
const CLEANUP_INTERVAL: Duration = Duration::from_secs(60);

/// Header the reverse proxy writes the client address into.
const FORWARDED_FOR: &str = "x-forwarded-for";

/// Client address of a request, as the reverse proxy reported it (pure).
///
/// # Arguments
///
/// * `headers` — the request headers.
///
/// # Returns
///
/// The last valid address of `X-Forwarded-For` (the one the nearest proxy
/// saw), or `None` when the header is missing or holds no address.
pub fn forwarded_client_ip(headers: &HeaderMap) -> Option<IpAddr> {
    headers
        .get_all(FORWARDED_FOR)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|entry| entry.trim().parse::<IpAddr>().ok())
        .next_back()
}

/// Rate-limit key: the client address from [`forwarded_client_ip`]; `None`
/// groups the requests that carry no address.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardedClientKey;

impl KeyExtractor for ForwardedClientKey {
    type Key = Option<IpAddr>;

    fn extract<T>(&self, req: &Request<T>) -> Result<Self::Key, GovernorError> {
        Ok(forwarded_client_ip(req.headers()))
    }
}

/// Puts every route of `router` under the per-client rate limit, and starts
/// the task that trims the limiter's memory. Over the limit a client gets
/// `429 Too Many Requests` with a `Retry-After` header.
///
/// Must be called inside the Tokio runtime (the cleanup task is spawned on
/// it).
///
/// # Arguments
///
/// * `router` — the fully registered router; routes added afterwards are
///   not limited.
pub fn limit(router: Router) -> Router {
    let config = GovernorConfigBuilder::default()
        .key_extractor(ForwardedClientKey)
        .period(REPLENISH_INTERVAL)
        .burst_size(BURST_SIZE)
        .finish()
        .expect("non-zero rate-limit period and burst size");

    let limiter = config.limiter().clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(CLEANUP_INTERVAL);
        loop {
            tick.tick().await;
            limiter.retain_recent();
        }
    });

    router.layer(GovernorLayer::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dioxus::server::axum::http::HeaderValue;

    fn headers(values: &[&str]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for value in values {
            map.append(FORWARDED_FOR, HeaderValue::from_str(value).unwrap());
        }
        map
    }

    #[test]
    fn missing_header_has_no_address() {
        assert_eq!(forwarded_client_ip(&HeaderMap::new()), None);
    }

    #[test]
    fn single_address_is_read() {
        assert_eq!(
            forwarded_client_ip(&headers(&["203.0.113.7"])),
            Some("203.0.113.7".parse().unwrap())
        );
    }

    #[test]
    fn last_entry_wins_across_lists_and_repeated_headers() {
        assert_eq!(
            forwarded_client_ip(&headers(&["198.51.100.1, 203.0.113.7"])),
            Some("203.0.113.7".parse().unwrap())
        );
        assert_eq!(
            forwarded_client_ip(&headers(&["198.51.100.1", "2001:db8::1"])),
            Some("2001:db8::1".parse().unwrap())
        );
    }

    #[test]
    fn garbage_entries_are_skipped() {
        assert_eq!(
            forwarded_client_ip(&headers(&["203.0.113.7, not-an-ip"])),
            Some("203.0.113.7".parse().unwrap())
        );
        assert_eq!(forwarded_client_ip(&headers(&["unknown"])), None);
    }
}
