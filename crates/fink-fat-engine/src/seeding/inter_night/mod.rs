//! Inter-night search: link a tracklet of an earlier night (the seed) to the
//! tracklets of the night being closed that one Keplerian orbit explains.
//!
//! - [`night_index`]: the sky index of one night's tracklets.
pub mod night_index;

pub use self::night_index::NightIndex;
