//! Keyset pagination shared by the SQL listings (a night's lineages, the
//! trash, the command history): each query asks for one row more than the
//! page size, and that extra row only tells whether a next page exists.

/// Splits the `limit + 1` rows of a keyset query into a page and the cursor
/// of the next one.
///
/// # Arguments
/// * `rows` — up to `limit + 1` rows, in the listing's order.
/// * `limit` — the page size.
/// * `cursor_of` — the keyset cursor of a row (its sort key).
///
/// # Return
/// The first `limit` rows, and the cursor of the last kept row only when
/// the extra row proves there is more.
pub fn split_page<T, C>(
    mut rows: Vec<T>,
    limit: usize,
    cursor_of: impl Fn(&T) -> C,
) -> (Vec<T>, Option<C>) {
    let has_more = rows.len() > limit;
    rows.truncate(limit);
    let next = if has_more {
        rows.last().map(cursor_of)
    } else {
        None
    };
    (rows, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_page_plus_one_has_a_next_cursor() {
        let (page, next) = split_page((1..=4).collect(), 3, |&row: &i64| row);
        assert_eq!(page, [1, 2, 3]);
        assert_eq!(next, Some(3));
    }

    #[test]
    fn the_last_page_has_no_cursor() {
        let (page, next) = split_page((1..=3).collect(), 3, |&row: &i64| row);
        assert_eq!(page, [1, 2, 3]);
        assert_eq!(next, None);
        assert_eq!(split_page(Vec::<i64>::new(), 3, |&row| row).1, None);
    }
}
