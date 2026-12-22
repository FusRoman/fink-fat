//! Spatial index of a visit's detections.
//!
//! The sky is tessellated into HEALPix cells ([`healpix_binner`], behind the
//! [`spatial_binner::SpatialBinner`] interface); the detections of one visit
//! are grouped by cell ([`bucket::BucketIndex`]), so that a lineage's cone
//! query only scans the cells it overlaps. The same index gives the local
//! detection density used as the clutter background of the branch scoring
//! ([`clutter_density`]).

pub mod bucket;
pub mod clutter_density;
pub mod healpix_binner;
pub mod spatial_binner;
