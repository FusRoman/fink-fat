//! How the homepage shows and filters the lineage class
//! ([`LineageClass`], defined in `fink-fat-types` and shared with the engine
//! that decides it): legend order, default visibility and the help text.
//!
//! Seeds and young lineages are hidden by default everywhere on the homepage
//! ([`HIDDEN_BY_DEFAULT`]): they are not yet stabilized and often wrong, and
//! they are the bulk of the population, so showing them slows every view
//! down. [`ClassReferenceList`] is the explanation the homepage's help
//! popovers show.

use dioxus::prelude::*;

pub use fink_fat_types::LineageClass;

/// The classes the homepage hides until the user turns them on.
pub const HIDDEN_BY_DEFAULT: [LineageClass; 2] = [LineageClass::Seed, LineageClass::Young];

/// The order of the legend chips and of the reference list: most evidence
/// first.
pub const LEGEND_ORDER: [LineageClass; 3] = [
    LineageClass::Protected,
    LineageClass::Young,
    LineageClass::Seed,
];

/// Why seeds and young lineages are hidden by default, shown at the top of
/// [`ClassReferenceList`].
pub const CLASS_VISIBILITY_NOTE: &str = "Seeds and young lineages are hidden by default in the \
    (a, e) plot, the 3D view and the lineage table. They are not stabilized yet: most of them are \
    chance pairings of unrelated detections that the tracker will drop, and their orbits are \
    poorly constrained. They also make up most of the population, so turning them on slows the \
    page down noticeably (more data to download and draw) for little scientific value.";

/// Reference entry of each class, in [`LEGEND_ORDER`].
pub const CLASS_ENTRIES: &[(LineageClass, &str)] = &[
    (
        LineageClass::Protected,
        "Enough evidence to be kept: at least the configured number of real observation updates \
         over the configured number of distinct nights. A stale protected lineage goes to the \
         trash instead of being deleted.",
    ),
    (
        LineageClass::Young,
        "Extended beyond its founding pair, but still below the protection thresholds. Deleted by \
         the tracker once stale.",
    ),
    (
        LineageClass::Seed,
        "Only its founding pair of observations, never extended since. Deleted by the tracker \
         once stale.",
    ),
];

/// The one-line tooltip of a class badge: whether the tracker may drop the
/// lineage on its own.
pub fn class_hint(class: LineageClass) -> &'static str {
    match class {
        LineageClass::Seed | LineageClass::Young => {
            "May disappear automatically if it stops receiving observations."
        }
        LineageClass::Protected => {
            "Protected: never deleted automatically. If it stops receiving observations, it goes \
             to the trash, where an admin can reactivate or archive it."
        }
    }
}

/// A class as a daisyUI badge, with [`class_hint`] as tooltip.
#[component]
pub fn ClassBadge(class: LineageClass) -> Element {
    rsx! {
        span {
            class: "badge badge-sm {class.badge_class()}",
            title: "{class_hint(class)}",
            "{class}"
        }
    }
}

/// [`CLASS_VISIBILITY_NOTE`] followed by [`CLASS_ENTRIES`] as badge-prefixed
/// definitions. Shared by every homepage help popover that mentions the
/// lineage class (the legend's class row, the (a, e) plot, the 3D view and
/// the lineage table).
#[component]
pub fn ClassReferenceList() -> Element {
    rsx! {
        p { class: "opacity-80 mb-2", "{CLASS_VISIBILITY_NOTE}" }
        dl { style: "columns: 2 16rem; column-gap: 1.5rem;",
            for (class , definition) in CLASS_ENTRIES {
                div { style: "break-inside: avoid; margin-bottom: 0.5rem;",
                    dt {
                        span { class: "badge badge-sm {class.badge_class()}", "{class.label()}" }
                    }
                    dd { class: "opacity-80", "{definition}" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_class_is_documented_once_in_legend_order() {
        let documented: Vec<LineageClass> = CLASS_ENTRIES.iter().map(|(class, _)| *class).collect();
        assert_eq!(documented, LEGEND_ORDER);
    }

    #[test]
    fn the_legend_lists_every_class_once() {
        let mut classes = LEGEND_ORDER.to_vec();
        classes.sort();
        assert_eq!(classes, LineageClass::ALL);
    }

    #[test]
    fn only_protected_is_shown_by_default() {
        for class in LineageClass::ALL {
            assert_eq!(
                HIDDEN_BY_DEFAULT.contains(&class),
                class != LineageClass::Protected
            );
        }
    }
}
