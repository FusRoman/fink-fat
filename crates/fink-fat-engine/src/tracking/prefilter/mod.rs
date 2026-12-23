//! The coarse pre-filter of a visit: which live lineages are worth a real
//! propagation, and how to find them without looking at the others.
//!
//! # The test
//!
//! A branch is propagated (one Kepler solve, then the gate) at a visit only
//! when its [`PrefilterPath`] at the visit's epoch falls in, or within its
//! search region of, a HEALPix cell holding one of the visit's alerts
//! ([`might_be_in_visit`]). Most lineages are nowhere near a given visit's
//! footprint: the test exists so they never pay for a propagation.
//!
//! # The path: predicted, not extrapolated
//!
//! The night is cut into windows of `prefilter_window_days` (one hour by
//! default) laid end to end from its first resolved visit
//! ([`Window::on_grid`]). When a window opens, every live branch's filter is
//! predicted — two-body motion, covariance included, the very prediction the
//! gate makes — at the window's end; its prediction at the window's start
//! is the previous window's end knot, carried over, so it costs one
//! prediction per branch per window. Between the two [`SkyKnot`]s the
//! position is a cubic Hermite curve ([`SkyCurve`]), exact at both ends.
//! Its error grows as the window's duration to the fourth power: over an
//! hour it stays well under a cell, curvature and diurnal parallax
//! included. A branch spawned at a visit already sits
//! at that visit: one prediction, to the window's end.
//!
//! ## Why not a straight line
//!
//! The pre-filter used to extrapolate a straight line from the filter's
//! stored state. Its error grows as `½·α̈·dt²` against a radius that does
//! not grow with `dt`, and a branch that fails the pre-filter is not
//! propagated, so `dt` kept growing on every consecutive miss. Measured on a
//! full ZTF-cadence run, the observations it lost sat a median of 45 arcsec
//! from a correct two-body prediction, after a median of 22.8 days without
//! an update. A first fix predicted each stale branch once per night and
//! extrapolated from there; it still extrapolated over the whole night, and
//! over a full day for a branch updated the night before, with no
//! prediction at all.
//!
//! ## Why the search region
//!
//! The test used to consult a fixed block of cells (~20 arcmin at
//! `healpix_depth: 8`), whatever the branch's uncertainty, while the gate
//! searches the branch's own region — wider for a young or long-unobserved
//! lineage. The pre-filter then cut lineages the gate would have matched.
//! The test now reaches the whole search region
//! ([`PrefilterPath::test_radius`]), with `quick_reject_radius_rad` as its
//! floor.
//!
//! # The index: finding the candidates without scanning every lineage
//!
//! Running the test on every live lineage at every visit is itself
//! `O(lineages × visits)` per night: at LSST scale it dominated the night's
//! time. The [`NightLineageIndex`] turns the question around: it maps each
//! sky cell to the lineages whose test may consult it during the window, so
//! a visit only looks up the cells its alerts occupy and runs the test on
//! the lineages found there. It is built with the paths, when a window
//! opens. A lineage that branches at a visit is registered again at once,
//! for the rest of the window.
//!
//! Only the epoch of the visit at hand is read: no window needs the end of
//! the night, so a streaming consumer, a short night or a late visit are
//! handled the same way.
//!
//! ## A superset, so the index changes nothing
//!
//! The index does not replace the test: it only selects the lineages the
//! test is run on. It is built to return **every** lineage whose test could
//! pass at an epoch of the window ([`path_coverage`] samples the path finely
//! enough that every cell the test can land in is covered), so a lineage it
//! leaves out would have failed the test anyway.
//!
//! A path moving too fast to be sampled cheaply, not finite, or with a
//! search region wider than `prefilter_wide_radius_rad` is marked *wide*: it
//! is a candidate at every visit.
//!
//! ## Causality
//!
//! Everything the index and the paths hold comes from the lineages' states,
//! the observer's ephemeris and the epoch of visits already received: they
//! never look ahead in the stream.
//!
//! # Layout
//!
//! Pure functions and types, free of [`Branch`](super::Branch) and of any
//! Kalman state, so they can be tested on their own:
//!
//! * [`track`]: knots, the curve between them and the path;
//! * [`decision`]: the test of one path against one visit;
//! * [`cover`]: the cells a path's test may consult over a window;
//! * [`index`]: windows and the cell → lineages index over one.
//!
//! [`path`] predicts a branch's knots and path ([`prefilter_path`]) from its
//! filter, and [`NightSession`](super::NightSession) maintains the paths and
//! the index.

pub mod cover;
pub mod decision;
pub mod index;
pub mod path;
pub mod track;

pub use cover::{Coverage, path_coverage};
pub use decision::might_be_in_visit;
pub use index::{NightLineageIndex, Window};
pub use path::{lineage_might_be_in_visit, prefilter_path};
pub use track::{PrefilterPath, SkyCurve, SkyKnot};
