//! The snapshot refresh as a piece of app-wide state: the admin's Tools
//! menu (in the navbar, on every page) starts it, and the population views
//! refetch once it lands.
//!
//! [`use_provide_snapshot_refresh`] creates the state once, in the app
//! shell; [`use_snapshot_refresh`] reads it anywhere below.

use dioxus::prelude::*;

use crate::homepage::refresh_status::{
    get_refresh_status, interpret_status, refresh_snapshot, PollVerdict, RefreshOutcome, RefreshUi,
};

/// How often the Refresh controls poll the build progress. The status call
/// reads no table, so this can be frequent enough for a smooth gauge.
const REFRESH_POLL_MS: u64 = 500;

/// Give up following a rebuild after this long, so a build that never
/// reports back does not leave a poll loop running for the whole session.
const REFRESH_POLL_TIMEOUT_MS: u64 = 10 * 60 * 1000;

/// How long a transient outcome ("Up to date", "Updated") stays on the
/// Refresh button before it returns to its idle label.
const REFRESH_FEEDBACK_MS: u64 = 4000;

/// The refresh state shared by the navbar and the population views.
#[derive(Clone, Copy, PartialEq)]
pub struct SnapshotRefresh {
    /// Bumped once a requested rebuild has actually landed. The population
    /// views read it inside their resource futures, so bumping it refetches
    /// them against the new snapshot.
    pub token: Signal<u64>,
    /// What the Refresh controls show.
    pub ui: Signal<RefreshUi>,
}

impl SnapshotRefresh {
    /// Asks the server for a rebuild and follows it until it lands, fails
    /// or times out. Ignored while a request is already being followed.
    ///
    /// # Arguments
    /// * `force` — `false` rebuilds only if the database changed; `true`
    ///   always rebuilds.
    pub fn request(self, force: bool) {
        let Self { mut token, mut ui } = self;
        if ui.peek().is_busy() {
            return;
        }
        ui.set(RefreshUi::Checking);

        spawn(async move {
            // The version before the request: the rebuild has landed once the
            // server reports a different one.
            let version_before = get_refresh_status().await.ok().and_then(|s| s.version);

            let final_ui = match refresh_snapshot(force).await {
                Err(e) => RefreshUi::Failed(e.to_string()),
                Ok(RefreshOutcome::UpToDate) => RefreshUi::UpToDate,
                Ok(RefreshOutcome::Started | RefreshOutcome::AlreadyRunning) => {
                    let mut waited = 0;
                    loop {
                        // A transport error mid-build is not fatal: keep
                        // polling until the timeout.
                        if let Ok(status) = get_refresh_status().await {
                            match interpret_status(&status, version_before) {
                                PollVerdict::Continue(next) => ui.set(next),
                                PollVerdict::Finished {
                                    ui: done,
                                    new_snapshot,
                                } => {
                                    if new_snapshot {
                                        token += 1;
                                    }
                                    break done;
                                }
                            }
                        }
                        if waited >= REFRESH_POLL_TIMEOUT_MS {
                            break RefreshUi::Failed(
                                "No answer from the server, the build may still be running"
                                    .to_string(),
                            );
                        }
                        crate::sleep_ms(REFRESH_POLL_MS).await;
                        waited += REFRESH_POLL_MS;
                    }
                }
            };

            // A failure stays visible until the next attempt; a success
            // fades back to the idle label.
            let transient = matches!(final_ui, RefreshUi::UpToDate | RefreshUi::Updated);
            ui.set(final_ui.clone());
            if transient {
                crate::sleep_ms(REFRESH_FEEDBACK_MS).await;
                if *ui.peek() == final_ui {
                    ui.set(RefreshUi::Idle);
                }
            }
        });
    }
}

/// Creates the refresh state and provides it to every component below.
/// Called once, by the app shell.
pub fn use_provide_snapshot_refresh() -> SnapshotRefresh {
    let token = use_signal(|| 0_u64);
    let ui = use_signal(|| RefreshUi::Idle);
    use_context_provider(|| SnapshotRefresh { token, ui })
}

/// The refresh state provided by the app shell.
pub fn use_snapshot_refresh() -> SnapshotRefresh {
    use_context::<SnapshotRefresh>()
}
