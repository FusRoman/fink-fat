//! Pure date and color arithmetic behind the night calendar: civil dates of
//! `night_id`s, the month grid, and the log color scale.
//!
//! A `night_id` is the integer MJD of the night's `dayObs`, a UTC civil
//! date. The conversion here is integer day arithmetic on that date, on
//! purpose: [`crate::format_epoch::iso_utc`] expects an MJD in TT and would
//! move a night that starts at 00:00 UTC to the day before.

/// MJD of 1970-01-01, the epoch of [`civil_from_days`].
const MJD_UNIX_EPOCH: i64 = 40_587;

/// Opacity of the faintest colored calendar cell (one alert), so that a
/// quiet night still reads as "data" next to an empty one.
pub const ALPHA_MIN: f32 = 0.15;

/// English month names, January first.
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Day names of the calendar header, Monday first.
pub const WEEKDAY_LABELS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/// A date of the proleptic Gregorian calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CivilDate {
    /// Year, e.g. `2026`.
    pub year: i32,
    /// Month, `1..=12`.
    pub month: u8,
    /// Day of the month, `1..=31`.
    pub day: u8,
}

impl std::fmt::Display for CivilDate {
    /// ISO 8601, `YYYY-MM-DD`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// A calendar month: what the calendar shows at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct YearMonth {
    /// Year, e.g. `2026`.
    pub year: i32,
    /// Month, `1..=12`.
    pub month: u8,
}

impl YearMonth {
    /// The month a date falls in.
    pub fn of(date: CivilDate) -> Self {
        Self {
            year: date.year,
            month: date.month,
        }
    }

    /// The month before this one.
    pub fn previous(self) -> Self {
        if self.month == 1 {
            Self {
                year: self.year - 1,
                month: 12,
            }
        } else {
            Self {
                year: self.year,
                month: self.month - 1,
            }
        }
    }

    /// The month after this one.
    pub fn next(self) -> Self {
        if self.month == 12 {
            Self {
                year: self.year + 1,
                month: 1,
            }
        } else {
            Self {
                year: self.year,
                month: self.month + 1,
            }
        }
    }

    /// Number of days in the month, leap years included.
    pub fn n_days(self) -> u8 {
        match self.month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            _ if is_leap_year(self.year) => 29,
            _ => 28,
        }
    }

    /// The `night_id` of a day of the month.
    ///
    /// # Arguments
    /// * `day` — day of the month, `1..=n_days()`.
    pub fn night_id(self, day: u8) -> i64 {
        civil_date_to_night_id(CivilDate {
            year: self.year,
            month: self.month,
            day,
        })
    }

    /// The first and last `night_id` of the month, both included.
    pub fn night_id_range(self) -> (i64, i64) {
        (self.night_id(1), self.night_id(self.n_days()))
    }

    /// Human-readable title, e.g. `December 2026`.
    pub fn label(self) -> String {
        let name = MONTH_NAMES[usize::from(self.month.clamp(1, 12) - 1)];
        format!("{name} {}", self.year)
    }
}

/// Whether `year` is a leap year of the Gregorian calendar.
fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Civil date of a day counted from 1970-01-01 (H. Hinnant's
/// `civil_from_days`, exact for every `i64` day of interest).
fn civil_from_days(days: i64) -> CivilDate {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    CivilDate {
        year: year as i32,
        month: month as u8,
        day: day as u8,
    }
}

/// Days from 1970-01-01 to a civil date, the inverse of
/// [`civil_from_days`].
fn days_from_civil(date: CivilDate) -> i64 {
    let month = i64::from(date.month);
    let year = i64::from(date.year) - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let yoe = year.rem_euclid(400);
    let doy =
        (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + i64::from(date.day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Civil date of a night.
///
/// # Arguments
/// * `night_id` — integer MJD of the night's `dayObs` (UTC).
///
/// # Return
/// The `dayObs` date: `51544` gives `2000-01-01`.
pub fn night_id_to_civil_date(night_id: i64) -> CivilDate {
    civil_from_days(night_id - MJD_UNIX_EPOCH)
}

/// The `night_id` of a civil date, the inverse of
/// [`night_id_to_civil_date`].
pub fn civil_date_to_night_id(date: CivilDate) -> i64 {
    days_from_civil(date) + MJD_UNIX_EPOCH
}

/// Position of a date in a Monday-first week.
///
/// # Return
/// `0` for Monday up to `6` for Sunday.
fn weekday_monday_first(date: CivilDate) -> usize {
    // 1970-01-01 was a Thursday, index 3.
    (days_from_civil(date) + 3).rem_euclid(7) as usize
}

/// The month as six Monday-first weeks, the layout of the calendar grid.
///
/// # Arguments
/// * `month` — the month to lay out.
///
/// # Return
/// `grid[week][weekday]` holds the day of the month, `None` for the cells
/// before the first day and after the last one. Six weeks always, so the
/// calendar keeps the same height from one month to the next.
pub fn month_grid(month: YearMonth) -> [[Option<u8>; 7]; 6] {
    let mut grid = [[None; 7]; 6];
    let offset = weekday_monday_first(CivilDate {
        year: month.year,
        month: month.month,
        day: 1,
    });
    for day in 1..=month.n_days() {
        let cell = offset + usize::from(day) - 1;
        grid[cell / 7][cell % 7] = Some(day);
    }
    grid
}

/// Opacity of a calendar cell on a log scale of the number of alerts.
///
/// `α_min + (1 − α_min)·ln(1 + n) / ln(1 + n_max)`, with `α_min =`
/// [`ALPHA_MIN`]: a log scale, because a night's alert count spans several
/// orders of magnitude between survey nights and nights cut short.
///
/// # Arguments
/// * `n` — alerts received during the night.
/// * `n_max` — the largest count of any night, the top of the scale.
///
/// # Return
/// `0.0` (no color) for `n <= 0`; otherwise a value in
/// `[ALPHA_MIN, 1.0]`, increasing with `n` and `1.0` from `n_max` on.
pub fn log_alpha(n: i64, n_max: i64) -> f32 {
    if n <= 0 {
        return 0.0;
    }
    let top = n_max.max(n) as f64;
    if top <= 1.0 {
        return 1.0;
    }
    let fraction = (n as f64).ln_1p() / top.ln_1p();
    ALPHA_MIN + (1.0 - ALPHA_MIN) * fraction as f32
}

/// A count short enough for a calendar cell: `950`, `8.9k`, `12k`,
/// `1.2M`.
///
/// # Arguments
/// * `n` — the count, `>= 0`.
pub fn compact_count(n: i64) -> String {
    let n = n.max(0) as f64;
    let (value, unit) = if n >= 1e6 {
        (n / 1e6, "M")
    } else if n >= 1e3 {
        (n / 1e3, "k")
    } else {
        return format!("{n}");
    };
    if value < 10.0 {
        format!("{:.1}{unit}", (value * 10.0).floor() / 10.0)
    } else {
        format!("{}{unit}", value.floor())
    }
}

/// A count with thin thousands separators, e.g. `48 213`.
///
/// # Arguments
/// * `n` — the count.
pub fn grouped_count(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push('\u{202f}');
        }
        out.push(digit);
    }
    if n < 0 {
        out.insert(0, '-');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(year: i32, month: u8, day: u8) -> CivilDate {
        CivilDate { year, month, day }
    }

    #[test]
    fn known_night_ids_map_to_their_dates() {
        assert_eq!(night_id_to_civil_date(51_544), date(2000, 1, 1));
        assert_eq!(night_id_to_civil_date(40_587), date(1970, 1, 1));
        assert_eq!(night_id_to_civil_date(0), date(1858, 11, 17));
        // Leap day, and the day after.
        assert_eq!(night_id_to_civil_date(60_369), date(2024, 2, 29));
        assert_eq!(night_id_to_civil_date(60_370), date(2024, 3, 1));
    }

    #[test]
    fn civil_dates_round_trip() {
        for night_id in 50_000..62_000 {
            let civil = night_id_to_civil_date(night_id);
            assert_eq!(civil_date_to_night_id(civil), night_id);
        }
    }

    #[test]
    fn month_lengths_follow_the_gregorian_rules() {
        let n_days = |year, month| YearMonth { year, month }.n_days();
        assert_eq!(n_days(2026, 1), 31);
        assert_eq!(n_days(2026, 4), 30);
        assert_eq!(n_days(2026, 2), 28);
        assert_eq!(n_days(2024, 2), 29);
        assert_eq!(n_days(2000, 2), 29);
        assert_eq!(n_days(1900, 2), 28);
    }

    #[test]
    fn month_navigation_wraps_years() {
        let december = YearMonth {
            year: 2026,
            month: 12,
        };
        assert_eq!(
            december.next(),
            YearMonth {
                year: 2027,
                month: 1
            }
        );
        assert_eq!(december.next().previous(), december);
        assert_eq!(
            YearMonth {
                year: 2026,
                month: 1
            }
            .previous(),
            YearMonth {
                year: 2025,
                month: 12
            }
        );
    }

    #[test]
    fn night_id_range_covers_the_month() {
        let february = YearMonth {
            year: 2024,
            month: 2,
        };
        let (first, last) = february.night_id_range();
        assert_eq!(night_id_to_civil_date(first), date(2024, 2, 1));
        assert_eq!(night_id_to_civil_date(last), date(2024, 2, 29));
        assert_eq!(last - first, 28);
    }

    /// Every day of the month appears exactly once, in order, starting on
    /// the right weekday.
    fn assert_grid_is_consistent(month: YearMonth, first_weekday: usize) {
        let grid = month_grid(month);
        let days: Vec<u8> = grid.iter().flatten().flatten().copied().collect();
        let expected: Vec<u8> = (1..=month.n_days()).collect();
        assert_eq!(days, expected, "{}", month.label());
        let first_cell = grid
            .iter()
            .flatten()
            .position(|cell| *cell == Some(1))
            .expect("day 1 is in the grid");
        assert_eq!(first_cell, first_weekday, "{}", month.label());
    }

    #[test]
    fn grids_place_every_day_on_its_weekday() {
        // February 2026: 28 days, starts on a Sunday (last column).
        assert_grid_is_consistent(
            YearMonth {
                year: 2026,
                month: 2,
            },
            6,
        );
        // February 2024: 29 days, starts on a Thursday.
        assert_grid_is_consistent(
            YearMonth {
                year: 2024,
                month: 2,
            },
            3,
        );
        // November 2026: 30 days, starts on a Sunday.
        assert_grid_is_consistent(
            YearMonth {
                year: 2026,
                month: 11,
            },
            6,
        );
        // December 2026: 31 days, starts on a Tuesday.
        assert_grid_is_consistent(
            YearMonth {
                year: 2026,
                month: 12,
            },
            1,
        );
        // March 2026: 31 days starting on a Sunday, the one layout that
        // needs all six weeks.
        let march = YearMonth {
            year: 2026,
            month: 3,
        };
        assert_grid_is_consistent(march, 6);
        assert_eq!(month_grid(march)[5][1], Some(31));
    }

    #[test]
    fn alpha_is_transparent_for_empty_nights() {
        assert_eq!(log_alpha(0, 1000), 0.0);
        assert_eq!(log_alpha(-3, 1000), 0.0);
    }

    #[test]
    fn alpha_spans_alpha_min_to_one() {
        let one = log_alpha(1, 100_000);
        assert!((ALPHA_MIN..ALPHA_MIN + 0.1).contains(&one), "{one}");
        assert!((log_alpha(100_000, 100_000) - 1.0).abs() < 1e-6);
        // Above the scale (a night newer than the max read): saturated.
        assert!((log_alpha(200_000, 100_000) - 1.0).abs() < 1e-6);
        // A single night of one alert is the whole scale.
        assert!((log_alpha(1, 1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn alpha_increases_with_the_count() {
        let mut previous = 0.0;
        for n in [1, 2, 10, 100, 1_000, 10_000, 100_000] {
            let alpha = log_alpha(n, 100_000);
            assert!(alpha > previous, "alpha({n}) = {alpha} <= {previous}");
            previous = alpha;
        }
    }

    #[test]
    fn labels_and_iso_dates() {
        assert_eq!(
            YearMonth {
                year: 2026,
                month: 12
            }
            .label(),
            "December 2026"
        );
        assert_eq!(date(2026, 2, 3).to_string(), "2026-02-03");
    }

    #[test]
    fn compact_counts_fit_a_cell() {
        assert_eq!(compact_count(0), "0");
        assert_eq!(compact_count(950), "950");
        assert_eq!(compact_count(8_978), "8.9k");
        assert_eq!(compact_count(12_345), "12k");
        assert_eq!(compact_count(1_250_000), "1.2M");
    }

    #[test]
    fn grouped_counts_separate_thousands() {
        assert_eq!(grouped_count(0), "0");
        assert_eq!(grouped_count(999), "999");
        assert_eq!(grouped_count(48_213), "48\u{202f}213");
        assert_eq!(grouped_count(1_234_567), "1\u{202f}234\u{202f}567");
        assert_eq!(grouped_count(-1_000), "-1\u{202f}000");
    }
}
