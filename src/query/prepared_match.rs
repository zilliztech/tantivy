//! Unscored text filters, for all rows of a snapshot or only for those that passed other filters.

use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use super::match_window::{
    for_each_row, insert, insert_block, phrase_window, TokenMatcher, Window, ROWS, WORDS,
};
use super::phrase_query::CandidatePhrase;
use crate::fastfield::{AliveBitSet, Column};
use crate::postings::TermInfo;
use crate::schema::{Field, IndexRecordOption};
use crate::{DocId, InvertedIndexReader, Searcher, SegmentReader, TantivyError, Term, TERMINATED};

/// How a document satisfies a tokenized query.
#[derive(Clone, Copy, Debug)]
pub enum MatchRule {
    /// Match at least this many query tokens (zero means one). Repeated clauses
    /// each contribute one, as in a BooleanQuery with only Should clauses.
    AtLeast(u32),
    /// Apply the unscored PhraseQuery semantics at the supplied token offsets.
    /// A single token reduces to a term lookup. An empty query never matches.
    Phrase {
        /// Maximum allowed displacement, as in [`super::PhraseQuery::set_slop`].
        slop: u32,
    },
}

/// A tokenized text or phrase filter bound to a single search snapshot.
pub struct PreparedMatch {
    searcher: Searcher,
    rule: MatchRule,
    row_id: Option<Field>,
    /// The segments that can match.
    segments: Vec<SegmentMatch>,
    /// The posting lists may have passed any row before this one.
    passed: DocId,
}

struct SegmentMatch {
    ord: u32,
    inverted: Arc<InvertedIndexReader>,
    /// The first document that holds a token.
    first_doc: DocId,
    max_doc: DocId,
    /// Rarest first, each with the positions of its tokens in the query.
    terms: Vec<(TermInfo, Vec<usize>)>,
    /// Open posting lists, while the windows are in the segment.
    matcher: Option<Matcher>,
}

enum Matcher {
    Tokens(TokenMatcher),
    Phrase(CandidatePhrase),
}

impl SegmentMatch {
    fn open(&self, rule: MatchRule) -> io::Result<Matcher> {
        let read = |info, option| self.inverted.read_postings_from_terminfo(info, option);
        Ok(match rule {
            MatchRule::AtLeast(min) => {
                let mut lists = Vec::with_capacity(self.terms.len());
                for (info, offsets) in &self.terms {
                    lists.push((offsets.len() as u32, read(info, IndexRecordOption::Basic)?));
                }
                Matcher::Tokens(TokenMatcher::new(lists, min, self.max_doc))
            }
            MatchRule::Phrase { slop } => {
                let mut lists = Vec::with_capacity(self.terms.len());
                for (info, _) in &self.terms {
                    lists.push(read(info, IndexRecordOption::WithFreqsAndPositions)?);
                }
                let offsets = self.terms.iter().map(|(_, offsets)| offsets.as_slice());
                Matcher::Phrase(CandidatePhrase::new(lists, offsets, slop))
            }
        })
    }

    /// Write the matches among the wanted rows of a window. The windows have to ascend.
    fn write_window(
        &mut self,
        rule: MatchRule,
        rows: Range<DocId>,
        want: &Window,
        output: &mut Output,
    ) -> io::Result<()> {
        if self.matcher.is_none() {
            self.matcher = Some(self.open(rule)?);
        }
        let start = rows.start;
        let hits = match self.matcher.as_mut().unwrap() {
            Matcher::Tokens(tokens) => tokens.window(rows, want),
            Matcher::Phrase(phrase) => phrase_window(phrase, start, want),
        };
        if let Some(hits) = hits {
            output.window(start, &hits);
        }
        Ok(())
    }
}

impl PreparedMatch {
    /// Prepare tokens from one indexed field, each with its position. Positions
    /// matter only for phrases.
    pub fn new(
        searcher: Searcher,
        field: Field,
        mut tokens: Vec<(usize, Term)>,
        rule: MatchRule,
    ) -> crate::Result<Self> {
        if tokens.iter().any(|(_, term)| term.field() != field) {
            return Err(TantivyError::InvalidArgument(
                "a text match requires a single field".into(),
            ));
        }
        let entry = searcher.schema().indexed_field_entry(field)?;
        if matches!(rule, MatchRule::Phrase { .. }) {
            tokens.sort_unstable();
            tokens.dedup();
        }
        let rule = match rule {
            MatchRule::AtLeast(0 | 1) => {
                // Only OR is idempotent. Repeated clauses count for higher minima.
                tokens.sort_unstable_by(|a, b| a.1.cmp(&b.1));
                tokens.dedup_by(|a, b| a.1 == b.1);
                MatchRule::AtLeast(1)
            }
            MatchRule::AtLeast(_) => rule,
            MatchRule::Phrase { .. } if tokens.len() < 2 => MatchRule::AtLeast(1),
            MatchRule::Phrase { .. } => {
                if !entry
                    .field_type()
                    .get_index_record_option()
                    .is_some_and(IndexRecordOption::has_positions)
                {
                    return Err(TantivyError::SchemaError(format!(
                        "Field {:?} does not have positions indexed",
                        entry.name()
                    )));
                }
                rule
            }
        };
        let mut offsets: BTreeMap<&Term, Vec<usize>> = BTreeMap::new();
        for (offset, term) in &tokens {
            offsets.entry(term).or_default().push(*offset);
        }
        let needed = match rule {
            MatchRule::AtLeast(min) => min as usize,
            MatchRule::Phrase { .. } => tokens.len(),
        };
        let mut segments = Vec::new();
        for (ord, reader) in (0..).zip(searcher.segment_readers()) {
            let inverted = reader.inverted_index(field)?;
            let mut terms = Vec::with_capacity(offsets.len());
            let mut held = 0;
            let mut first_doc = TERMINATED;
            for (term, offsets) in &offsets {
                let Some(info) = inverted.get_term_info(term)? else {
                    continue;
                };
                held += offsets.len();
                let postings =
                    inverted.read_block_postings_from_terminfo(&info, IndexRecordOption::Basic)?;
                first_doc = first_doc.min(postings.doc(0));
                terms.push((info, offsets.clone()));
            }
            if held < needed {
                continue;
            }
            terms.sort_by_key(|(info, _)| info.doc_freq);
            segments.push(SegmentMatch {
                ord,
                inverted,
                first_doc,
                max_doc: reader.max_doc(),
                terms,
                matcher: None,
            });
        }
        Ok(Self {
            searcher,
            rule,
            row_id: None,
            segments,
            passed: 0,
        })
    }

    /// Use external row offsets from an i64 fast field. Every live document must
    /// have at least one row offset, and all its offsets must fit the output.
    /// This mapping only supports full writes because it has no inverse.
    pub fn with_row_id_field(mut self, field: Field) -> Self {
        self.row_id = Some(field);
        self
    }

    /// OR matching rows into the first `bit_len` bits of `out`, preserving padding.
    /// With no mask, `start` must be zero and the output must cover the snapshot.
    /// Otherwise bit `i` of both bitmaps refers to row `start + i`. Set every
    /// wanted bit to request a contiguous chunk. Ascending chunks reuse postings.
    /// The mask has exactly `bit_len.div_ceil(64)` words, `out` can have more.
    ///
    /// Returns `false` without writing if the mask needs a row-to-document mapping
    /// the index does not have. Then only the full result is available, and with
    /// several segments it needs a row id field.
    /// Discard the output on error.
    pub fn match_into(
        &mut self,
        start: DocId,
        wanted: Option<&[u64]>,
        out: &mut [u64],
        bit_len: usize,
    ) -> crate::Result<bool> {
        let Some(want) = wanted else {
            if start != 0 {
                return Err(TantivyError::InvalidArgument(
                    "a full text match must start at row zero".into(),
                ));
            }
            self.write_all(out, bit_len)?;
            return Ok(true);
        };
        if want.len() != bit_len.div_ceil(64) || out.len() < want.len() {
            return Err(TantivyError::InvalidArgument(
                "text match bitmaps do not cover the requested rows".into(),
            ));
        }
        if self.row_id.is_some() || !self.shares_doc_ids() {
            return Ok(false);
        }
        // A caller can start the next chunk inside the final bitmap word.
        let tail_mask = u64::MAX >> ((64 - bit_len % 64) % 64);
        let end = u64::from(start) + bit_len as u64;
        if end > u64::from(TERMINATED) {
            return Err(TantivyError::InvalidArgument(
                "the range exceeds the highest document id".into(),
            ));
        }
        let end = end as DocId;
        if start < self.passed {
            self.rewind();
        }
        self.passed = end;
        for (i, words) in want.chunks(WORDS).enumerate() {
            if words.iter().all(|&word| word == 0) {
                continue;
            }
            let from = start + i as DocId * ROWS;
            let rows = from..end.min(from + ROWS);
            let mut padded;
            let want = match words.try_into() {
                Ok(window) if rows.len() == ROWS as usize => window,
                _ => {
                    padded = [0; WORDS];
                    padded[..words.len()].copy_from_slice(words);
                    padded[words.len() - 1] &= tail_mask;
                    &padded
                }
            };
            for segment in &mut self.segments {
                if rows.end <= segment.first_doc || rows.start >= segment.max_doc {
                    segment.matcher = None;
                    continue;
                }
                let mut output = Output {
                    words: &mut *out,
                    start,
                    alive: self.searcher.segment_reader(segment.ord).alive_bitset(),
                    row_ids: None,
                };
                segment.write_window(self.rule, rows.clone(), want, &mut output)?;
            }
        }
        Ok(true)
    }

    /// Set the bits of all matching rows of the snapshot. Row `i` is bit
    /// `i % 64` of word `i / 64`. Discard the output on error.
    fn write_all(&mut self, words: &mut [u64], bit_len: usize) -> crate::Result<()> {
        let schema = self.searcher.schema();
        let readers = self.searcher.segment_readers();
        if words.len() < bit_len.div_ceil(64) {
            return Err(TantivyError::InvalidArgument(
                "bitmap does not cover the requested rows".into(),
            ));
        }
        let row_ids = match self.row_id {
            Some(field) if field.field_id() as usize >= schema.num_fields() => {
                return Err(TantivyError::InvalidArgument("unknown row id field".into()));
            }
            Some(field) => {
                // The mapping must fit even in segments that contain no query terms.
                let name = schema.get_field_name(field);
                let columns = readers
                    .iter()
                    .map(|reader| checked_row_ids(reader, name, bit_len))
                    .collect::<crate::Result<Vec<_>>>()?;
                Some(columns)
            }
            None if !self.shares_doc_ids() => {
                return Err(TantivyError::InvalidArgument(
                    "multi-segment bitmaps require externally assigned document ids".into(),
                ));
            }
            // With external ids, the highest id can exceed the document count.
            None if readers.iter().any(|r| r.max_doc() as usize > bit_len) => {
                return Err(TantivyError::InvalidArgument(
                    "bitmap does not cover the snapshot".into(),
                ));
            }
            None => None,
        };
        self.rewind();
        for segment in &mut self.segments {
            let mut output = Output {
                words: &mut *words,
                start: 0,
                alive: self.searcher.segment_reader(segment.ord).alive_bitset(),
                row_ids: row_ids.as_ref().map(|ids| &ids[segment.ord as usize]),
            };
            if matches!(self.rule, MatchRule::AtLeast(1)) {
                for (info, _) in &segment.terms {
                    let mut blocks = segment
                        .inverted
                        .read_block_postings_from_terminfo(info, IndexRecordOption::Basic)?;
                    while !blocks.docs().is_empty() {
                        output.docs(blocks.docs());
                        blocks.advance();
                    }
                }
            } else {
                let all = [u64::MAX; WORDS];
                let first = segment.first_doc / ROWS * ROWS;
                for start in (first..segment.max_doc).step_by(ROWS as usize) {
                    let rows = start..segment.max_doc.min(start + ROWS);
                    segment.write_window(self.rule, rows, &all, &mut output)?;
                }
                // Only masked writes reuse posting cursors between calls.
                segment.matcher = None;
            }
        }
        Ok(())
    }

    /// Whether a document id means the same row in every segment.
    fn shares_doc_ids(&self) -> bool {
        self.searcher.schema().user_specified_doc_id() || self.searcher.segment_readers().len() <= 1
    }

    fn rewind(&mut self) {
        for segment in &mut self.segments {
            segment.matcher = None;
        }
    }
}

fn checked_row_ids(
    reader: &SegmentReader,
    name: &str,
    bit_len: usize,
) -> crate::Result<Column<i64>> {
    let ids = reader.fast_fields().i64(name)?;
    let fits = |row| usize::try_from(row).is_ok_and(|row| row < bit_len);
    if ids.get_cardinality().is_full() && fits(ids.min_value()) && fits(ids.max_value()) {
        return Ok(ids);
    }
    // Column bounds can be conservative and include deleted documents.
    for doc in reader.doc_ids_alive() {
        let mut rows = ids.values_for_doc(doc).peekable();
        if rows.peek().is_none() {
            return Err(TantivyError::InvalidArgument(
                "document has no row id".into(),
            ));
        }
        if !rows.all(fits) {
            return Err(TantivyError::InvalidArgument(
                "row id exceeds the output bitmap".into(),
            ));
        }
    }
    Ok(ids)
}

/// Receives the matching documents of a segment.
struct Output<'a> {
    words: &'a mut [u64],
    /// The document of bit 0, unless a fast field maps documents to rows.
    start: DocId,
    alive: Option<&'a AliveBitSet>,
    row_ids: Option<&'a Column<i64>>,
}

impl Output<'_> {
    fn is_direct(&self) -> bool {
        self.alive.is_none() && self.row_ids.is_none()
    }

    fn docs(&mut self, docs: &[DocId]) {
        if self.is_direct() {
            insert_block(self.words, self.start, docs);
        } else {
            for &doc in docs {
                self.doc(doc);
            }
        }
    }

    fn window(&mut self, start: DocId, hits: &Window) {
        if self.is_direct() {
            let first = (start - self.start) as usize / 64;
            for (word, hits) in self.words[first..].iter_mut().zip(hits) {
                *word |= hits;
            }
            return;
        }
        for_each_row(hits, |row| self.doc(start + row));
    }

    fn doc(&mut self, doc: DocId) {
        if self.alive.is_some_and(|alive| alive.is_deleted(doc)) {
            return;
        }
        let Some(row_ids) = self.row_ids else {
            insert(self.words, (doc - self.start) as usize);
            return;
        };
        for row in row_ids.values_for_doc(doc) {
            insert(self.words, row as usize);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::phrase_query::tests::create_index;

    #[test]
    fn segments_are_open_while_ranges_go_through_them() -> crate::Result<()> {
        use crate::merge_policy::NoMergePolicy;
        use crate::schema::{Schema, TEXT_WITH_DOC_ID};
        use crate::{Index, IndexWriter};

        let mut schema = Schema::builder();
        schema.enable_user_specified_doc_id();
        let field = schema.add_text_field("text", TEXT_WITH_DOC_ID);
        let index = Index::create_in_ram(schema.build());
        // Each segment has a row in two neighbouring windows.
        for i in 0..4 {
            let mut writer: IndexWriter = index.writer_for_tests()?;
            writer.set_merge_policy(Box::new(NoMergePolicy));
            for id in [i * ROWS + i, (i + 1) * ROWS + i] {
                writer.add_document_with_doc_id(id, doc!(field => "red blue"))?;
            }
            writer.commit()?;
            writer.wait_merging_threads()?;
        }
        let searcher = index.reader()?.searcher();
        let terms = vec![
            (0, Term::from_field_text(field, "red")),
            (1, Term::from_field_text(field, "blue")),
        ];
        for rule in [
            MatchRule::AtLeast(1),
            MatchRule::AtLeast(2),
            MatchRule::Phrase { slop: 0 },
        ] {
            let mut query = PreparedMatch::new(searcher.clone(), field, terms.clone(), rule)?;
            // Going back opens the segments again.
            for (i, hits, open) in [
                (0, 0b1, 1),
                (1, 0b11, 2),
                (2, 0b110, 2),
                (0, 0b1, 1),
                (3, 0b1100, 2),
                (4, 0b1000, 1),
            ] {
                let mut out = [0; WORDS];
                assert!(query.match_into(i * ROWS, Some(&[u64::MAX; WORDS]), &mut out, 8192)?);
                assert_eq!(out[0], hits, "{rule:?}, window {i}");
                let is_open = |segment: &&SegmentMatch| segment.matcher.is_some();
                assert_eq!(query.segments.iter().filter(is_open).count(), open);
            }
        }
        Ok(())
    }

    #[test]
    fn only_masked_writes_keep_posting_cursors() -> crate::Result<()> {
        let index = create_index(&["red blue", "red blue"])?;
        let field = index.schema().get_field("text")?;
        let searcher = index.reader()?.searcher();
        let terms = vec![
            (0, Term::from_field_text(field, "red")),
            (1, Term::from_field_text(field, "blue")),
        ];
        for rule in [MatchRule::AtLeast(2), MatchRule::Phrase { slop: 0 }] {
            let mut query = PreparedMatch::new(searcher.clone(), field, terms.clone(), rule)?;
            assert!(query.match_into(0, Some(&[1]), &mut [0], 1)?);
            assert!(query.segments[0].matcher.is_some());
            let mut full = [0];
            assert!(query.match_into(0, None, &mut full, 2)?);
            assert_eq!(full, [3]);
            assert!(query.segments[0].matcher.is_none());
            let mut first = [0];
            assert!(query.match_into(0, Some(&[1]), &mut first, 1)?);
            assert_eq!(first, [1]);
        }
        Ok(())
    }
}
