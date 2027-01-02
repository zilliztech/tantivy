//! Evaluate a text filter one window of rows at a time, reading only what the wanted rows need.
//! Posting lists become bitmaps, so that the rules are plain bit operations. Lists with few
//! postings per window are cheaper without.

use std::ops::Range;

use super::phrase_query::CandidatePhrase;
use crate::postings::SegmentPostings;
use crate::{DocId, DocSet};

pub(super) const WORDS: usize = 128;
pub(super) const ROWS: DocId = WORDS as DocId * 64;
/// One bit per row, starting with the first row of the window.
pub(super) type Window = [u64; WORDS];

/// Finding a row in a list costs about as much as reading this many postings.
const POSTINGS_PER_SEEK: u64 = 16;
/// Reading into a bitmap costs about as much as this many more postings.
const READ: u64 = 64;
/// Read up to this many postings without counting the wanted rows first.
const SHORT_READ: u64 = 256;

/// Finds the rows of a segment that hold enough tokens of a query.
pub(super) struct TokenMatcher {
    /// Rarest first, each with the number of tokens it stands for.
    lists: Vec<(u32, SegmentPostings)>,
    min: u32,
    /// Number of rows that the lists span, at least a window.
    span: u64,
    /// Whether to [`Self::walk`] through the lists.
    sparse: bool,
    /// See [`combine`].
    digits: Vec<Window>,
}

impl TokenMatcher {
    pub(super) fn new(lists: Vec<(u32, SegmentPostings)>, min: u32, max_doc: DocId) -> Self {
        let first = lists.iter().map(|(_, list)| list.doc()).min().unwrap_or(0);
        let span = u64::from(max_doc.saturating_sub(first).max(ROWS));
        let tokens: u32 = lists.iter().map(|(tokens, _)| tokens).sum();
        let digits = u32::BITS - tokens.leading_zeros();
        // The longest list to go through: all of them if one token is enough, the
        // rarest if all tokens are needed.
        let walked = match min {
            1 => lists.last(),
            _ if min == tokens => lists.first(),
            _ => None,
        };
        let sparse = walked.is_some_and(|(_, list)| expected(list, &(0..ROWS), span) <= READ);
        Self {
            lists,
            min,
            span,
            sparse,
            digits: vec![[0; WORDS]; digits as usize],
        }
    }

    /// The rows of `want` that match, or `None` if there are none. `rows` is
    /// the range that `want` covers, up to the last row that can match. These
    /// ranges have to ascend.
    pub(super) fn window(&mut self, rows: Range<DocId>, want: &Window) -> Option<Window> {
        // Tokens of the lists that reach into the window.
        let reaching = self.lists.iter().filter(|(_, list)| list.doc() < rows.end);
        let open = reaching.map(|(tokens, _)| tokens).sum();
        if open < self.min {
            return None;
        }
        if self.sparse {
            return self.walk(rows, want);
        }
        let longest = expected(&self.lists.last()?.1, &rows, self.span);
        if count_few(want).is_some_and(|wanted| look_up_pays(wanted, longest)) {
            return self.few_rows(rows, open, want);
        }
        // Bound sequential reads by the first and last wanted words. Bitmap offsets
        // stay relative to rows.start, and the next range may start inside the last word.
        let first_word = want.iter().position(|&word| word != 0)? as DocId;
        let last_word = want.iter().rposition(|&word| word != 0)? as DocId;
        let scan_start = rows.start + first_word * 64;
        let scan_end = rows
            .end
            .min(rows.start.saturating_add((last_word + 1) * 64));
        let Self {
            lists,
            min,
            span,
            digits,
            ..
        } = self;
        let mut hits = *want;
        combine(
            lists,
            *min,
            rows.end,
            open,
            digits,
            &mut hits,
            |list, hits, found| {
                let expected = expected(list, &rows, *span);
                if expected > SHORT_READ && look_up_pays(count_open(hits, found), expected) {
                    look_up(list, hits, found, |row| rows.start + row);
                } else {
                    seek(list, scan_start);
                    list.for_each_block_until(scan_end, |docs| {
                        insert_block(found, rows.start, docs)
                    });
                }
            },
        )
        .then_some(hits)
    }

    /// The same for short lists, one posting at a time. If all tokens are needed,
    /// look up the postings of the rarest list in the others.
    fn walk(&mut self, rows: Range<DocId>, want: &Window) -> Option<Window> {
        let n = if self.min == 1 { self.lists.len() } else { 1 };
        let (walked, others) = self.lists.split_at_mut(n);
        let mut hits = [0; WORDS];
        let mut any = 0;
        for (_, list) in walked {
            let mut doc = seek(list, rows.start);
            while doc < rows.end {
                let row = (doc - rows.start) as usize;
                let mut hit = want[row / 64] & 1 << (row % 64);
                for (_, list) in &mut *others {
                    if hit != 0 && seek(list, doc) != doc {
                        hit = 0;
                    }
                }
                hits[row / 64] |= hit;
                any |= hit;
                doc = list.advance();
            }
        }
        (any != 0).then_some(hits)
    }

    /// The same for at most 64 wanted rows. Each of them gets a bit of a single word.
    fn few_rows(&mut self, rows: Range<DocId>, open: u32, want: &Window) -> Option<Window> {
        let Self {
            lists,
            min,
            span,
            digits,
            ..
        } = self;
        let mut wanted = [0; 64];
        let mut len = 0;
        for_each_row(want, |row| {
            wanted[len] = rows.start + row;
            len += 1;
        });
        let wanted = &wanted[..len];
        let mut hits = [u64::MAX.checked_shr(64 - len as u32).unwrap_or(0)];
        let any = combine(
            lists,
            *min,
            rows.end,
            open,
            &mut [[0]; u32::BITS as usize][..digits.len()],
            &mut hits,
            |list, hits, found| {
                if look_up_pays(count_open(hits, found), expected(list, &rows, *span)) {
                    look_up(list, hits, found, |i| wanted[i as usize]);
                    return;
                }
                let mut doc = seek(list, wanted[0]);
                while doc <= wanted[len - 1] {
                    let row = (doc - rows.start) as usize;
                    if want[row / 64] >> (row % 64) & 1 == 1 {
                        found[0] |= 1 << wanted.partition_point(|&wanted| wanted < doc);
                    }
                    doc = list.advance();
                }
            },
        );
        if !any {
            return None;
        }
        let mut matches = [0; WORDS];
        for_each_row(&hits, |i| {
            insert(&mut matches, (wanted[i as usize] - rows.start) as usize);
        });
        Some(matches)
    }
}

/// The postings of `list` in `rows`, assuming that it is spread evenly.
fn expected(list: &SegmentPostings, rows: &Range<DocId>, span: u64) -> u64 {
    u64::from(list.doc_freq()) * u64::from(rows.end - rows.start) / span
}

/// Whether finding `rows` rows in a list costs less than reading `postings` postings.
fn look_up_pays(rows: u64, postings: u64) -> bool {
    rows * POSTINGS_PER_SEEK < READ + postings
}

/// Reduce `hits` to the rows below `end` that hold at least `min` tokens and
/// return whether any are left. `open` counts the tokens of the lists that
/// reach there. `read` adds the rows of a list to a bitmap and may leave out
/// those that are not in `hits`. `digits` is space to count the tokens of each
/// row in binary, one bitmap per digit.
fn combine<const N: usize>(
    lists: &mut [(u32, SegmentPostings)],
    min: u32,
    end: DocId,
    mut open: u32,
    digits: &mut [[u64; N]],
    hits: &mut [u64; N],
    mut read: impl FnMut(&mut SegmentPostings, &[u64; N], &mut [u64; N]),
) -> bool {
    let lists = lists.iter_mut().filter(|(_, list)| list.doc() < end);
    if min == 1 {
        // One token is enough. The most common one leaves the fewest rows to look up.
        let mut found = [0; N];
        for (_, list) in lists.rev() {
            read(list, hits, &mut found);
        }
        return intersect(hits, &found);
    }
    if open == min {
        for (_, list) in lists {
            let mut found = [0; N];
            read(list, hits, &mut found);
            if !intersect(hits, &found) {
                return false;
            }
        }
        return true;
    }
    digits.fill([0; N]);
    for (tokens, list) in lists {
        // Drop the rows that the open lists cannot complete.
        if open < min && !retain_at_least(hits, digits, min - open) {
            return false;
        }
        let mut found = [0; N];
        read(list, hits, &mut found);
        add(digits, &found, *tokens);
        open -= *tokens;
    }
    retain_at_least(hits, digits, min)
}

/// The rows of `want` that hold the phrase. Positions are read for wanted rows
/// only. The windows have to ascend.
pub(super) fn phrase_window(
    phrase: &mut CandidatePhrase,
    start: DocId,
    want: &Window,
) -> Option<Window> {
    let mut hits = [0; WORDS];
    let mut any = false;
    let mut row = 0;
    while let Some(next) = next_row(want, row) {
        let (doc, hit) = phrase.check(start + next);
        if hit {
            insert(&mut hits, next as usize);
            any = true;
        }
        // No row before `doc` holds all words.
        row = (doc - start).max(next + 1);
    }
    any.then_some(hits)
}

/// Mark the rows of `want` that are in the list, unless they are marked
/// already. `doc` maps rows to documents.
#[inline]
fn look_up<const N: usize>(
    list: &mut SegmentPostings,
    want: &[u64; N],
    found: &mut [u64; N],
    doc: impl Fn(DocId) -> DocId,
) {
    for (i, (want, found)) in want.iter().zip(found).enumerate() {
        let mut open = want & !*found;
        while open != 0 {
            let row = open.trailing_zeros();
            let doc = doc(i as DocId * 64 + row);
            *found |= u64::from(seek(list, doc) == doc) << row;
            open &= open - 1;
        }
    }
}

#[inline]
fn seek(list: &mut SegmentPostings, doc: DocId) -> DocId {
    if list.doc() < doc {
        list.seek(doc)
    } else {
        list.doc()
    }
}

/// The first row at or after `row`.
#[inline]
fn next_row(rows: &[u64], row: DocId) -> Option<DocId> {
    let mut i = row as usize / 64;
    let mut bits = rows.get(i)? & (u64::MAX << (row % 64));
    while bits == 0 {
        i += 1;
        bits = *rows.get(i)?;
    }
    Some(i as DocId * 64 + bits.trailing_zeros())
}

#[inline]
pub(super) fn for_each_row(rows: &[u64], mut visit: impl FnMut(DocId)) {
    for (i, &word) in rows.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            visit(i as DocId * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
}

/// The number of rows in `want` that are not marked yet.
fn count_open<const N: usize>(want: &[u64; N], found: &[u64; N]) -> u64 {
    let open = want.iter().zip(found).map(|(want, found)| want & !found);
    u64::from(open.map(u64::count_ones).sum::<u32>())
}

/// The number of rows, unless there are more than 64.
fn count_few(rows: &Window) -> Option<u64> {
    let mut n = 0;
    for part in rows.chunks_exact(16) {
        n += part.iter().map(|word| word.count_ones()).sum::<u32>();
        if n > 64 {
            return None;
        }
    }
    Some(u64::from(n))
}

fn intersect<const N: usize>(rows: &mut [u64; N], other: &[u64; N]) -> bool {
    let mut any = 0;
    for (row, other) in rows.iter_mut().zip(other) {
        *row &= other;
        any |= *row;
    }
    any != 0
}

/// Add `tokens` to the count of each row in `rows`.
fn add<const N: usize>(digits: &mut [[u64; N]], rows: &[u64; N], tokens: u32) {
    for first in 0..digits.len() {
        if tokens >> first & 1 == 0 {
            continue;
        }
        let mut carry = *rows;
        for digit in &mut digits[first..] {
            let mut any = 0;
            for (digit, carry) in digit.iter_mut().zip(&mut carry) {
                let both = *digit & *carry;
                *digit ^= *carry;
                *carry = both;
                any |= both;
            }
            if any == 0 {
                break;
            }
        }
    }
}

/// Keep the rows with a count of at least `min`.
fn retain_at_least<const N: usize>(rows: &mut [u64; N], digits: &[[u64; N]], min: u32) -> bool {
    let mut enough = [u64::MAX; N];
    for (i, digit) in digits.iter().enumerate() {
        for (enough, digit) in enough.iter_mut().zip(digit) {
            *enough = if min >> i & 1 == 1 {
                *enough & digit
            } else {
                *enough | digit
            };
        }
    }
    intersect(rows, &enough)
}

#[inline]
pub(super) fn insert(words: &mut [u64], bit: usize) {
    words[bit / 64] |= 1 << (bit % 64);
}

/// Set the bits of ascending documents. Bit 0 is document `start`.
#[inline]
pub(super) fn insert_block(words: &mut [u64], start: DocId, docs: &[DocId]) {
    // Neighbours often share a word. Write it once instead of once per document.
    let mut groups = docs.chunks_exact(8);
    for group in &mut groups {
        let first = group[0] - start;
        if first ^ (group[7] - start) < 64 {
            let mask = group
                .iter()
                .fold(0, |mask, &doc| mask | 1u64.wrapping_shl(doc - start));
            words[first as usize / 64] |= mask;
        } else {
            for &doc in group {
                insert(words, (doc - start) as usize);
            }
        }
    }
    for &doc in groups.remainder() {
        insert(words, (doc - start) as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_stops_after_the_last_wanted_word_or_at_the_range_end() {
        let docs: Vec<DocId> = (0..2048).collect();
        let list = SegmentPostings::create_from_docs(&docs);
        let mut matcher = TokenMatcher::new(vec![(1, list)], 1, 2048);

        let mut want = [0; WORDS];
        want[3] = u64::MAX;
        want[5] = u64::MAX;
        assert_eq!(matcher.window(7..1024, &want), Some(want));
        assert_eq!(matcher.lists[0].1.doc(), 7 + 6 * 64);

        // Preserve the next posting when a range ends partway through a word.
        let mut want = [0; WORDS];
        want[0] = u64::MAX;
        want[1] = 1;
        assert_eq!(matcher.window(1024..1089, &want), Some(want));
        assert_eq!(matcher.lists[0].1.doc(), 1089);
    }

    #[test]
    fn few_rows_include_the_first_and_the_last() {
        let list = |docs: &[DocId]| (1, SegmentPostings::create_from_docs(docs));
        let all: Vec<DocId> = (0..ROWS).collect();
        // The short lists are read, the long one is looked up.
        let lists = vec![list(&[5000]), list(&[10, 4000, 8000]), list(&all)];
        let mut matcher = TokenMatcher::new(lists, 2, ROWS);
        let window = |rows: &[usize]| {
            let mut window = [0; WORDS];
            rows.iter().for_each(|&row| insert(&mut window, row));
            window
        };
        assert_eq!(
            matcher.window(0..ROWS, &window(&[10, 11, 12, 4000, 8000])),
            Some(window(&[10, 4000, 8000]))
        );
    }
}
