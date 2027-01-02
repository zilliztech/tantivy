use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tantivy::collector::Count;
use tantivy::merge_policy::NoMergePolicy;
use tantivy::query::{MatchRule, PhraseQuery, PreparedMatch, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Schema, STORED, STRING, TEXT, TEXT_WITH_DOC_ID};
use tantivy::{doc, Index, IndexWriter, Searcher, Term, TERMINATED};

/// Decide without an index whether a row matches.
fn matches(row: &[&str], tokens: &[(usize, &str)], rule: MatchRule) -> bool {
    let slop = match rule {
        MatchRule::AtLeast(min) => {
            let held = tokens.iter().filter(|(_, word)| row.contains(word));
            return held.count() >= min.max(1) as usize;
        }
        MatchRule::Phrase { slop } => i64::from(slop),
    };
    // Every token needs a position of its own. Relative to their places in
    // the phrase these positions may be at most `slop` apart.
    fn place<'a>(
        row: &mut Vec<&'a str>,
        tokens: &[(usize, &'a str)],
        low: i64,
        high: i64,
        slop: i64,
    ) -> bool {
        let Some((&(offset, word), rest)) = tokens.split_first() else {
            return true;
        };
        (0..row.len()).any(|at| {
            let shift = at as i64 - offset as i64;
            let (low, high) = (low.min(shift), high.max(shift));
            if row[at] != word || high - low > slop {
                return false;
            }
            row[at] = "";
            let found = place(row, rest, low, high, slop);
            row[at] = word;
            found
        })
    }
    let mut tokens = tokens.to_vec();
    tokens.sort_unstable();
    tokens.dedup();
    !tokens.is_empty() && place(&mut row.to_vec(), &tokens, i64::MAX / 2, i64::MIN / 2, slop)
}

struct Rows {
    searcher: Searcher,
    field: Field,
    /// Words of each row. Rows without a document are `None`.
    words: Vec<Option<Vec<&'static str>>>,
}

/// Rows of random words. `step` leaves gaps between the ids, `segments` splits
/// the rows evenly, and rows with the word "remove" are deleted.
fn random_rows(
    rng: &mut StdRng,
    docs: usize,
    step: usize,
    segments: usize,
) -> tantivy::Result<Rows> {
    let mut schema = Schema::builder();
    schema.enable_user_specified_doc_id();
    let field = schema.add_text_field("text", TEXT_WITH_DOC_ID);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    let mut words = vec![None; docs * step];
    for doc in 0..docs {
        // "burst" is in every row of a short run and nowhere else.
        let burst = (docs / 3..docs / 3 + 700).contains(&doc);
        let mut row = Vec::new();
        for (word, share) in [
            ("most", 0.9),
            ("half", 0.5),
            ("some", 0.1),
            ("few", 0.005),
            ("rare", 0.001),
            ("burst", if burst { 1.0 } else { 0.0 }),
            ("remove", if segments > 1 { 0.05 } else { 0.0 }),
        ] {
            while rng.gen_bool(share) && row.len() < 9 {
                row.insert(rng.gen_range(0..=row.len()), word);
            }
        }
        writer.add_document_with_doc_id((doc * step) as u32, doc!(field => row.join(" ")))?;
        words[doc * step] = Some(row).filter(|row| !row.contains(&"remove"));
        if (doc + 1) % docs.div_ceil(segments) == 0 {
            writer.commit()?;
        }
    }
    writer.delete_term(Term::from_field_text(field, "remove"));
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), segments);
    Ok(Rows {
        searcher,
        field,
        words,
    })
}

fn bit(words: &[u64], i: usize) -> bool {
    words
        .get(i / 64)
        .is_some_and(|word| word >> (i % 64) & 1 == 1)
}

#[test]
fn ranges_and_full_writes_agree_with_a_plain_evaluation() -> tantivy::Result<()> {
    let mut rng = StdRng::seed_from_u64(45);
    for (docs, step, segments) in [(20_000, 1, 1), (6_000, 3, 3)] {
        let rows = random_rows(&mut rng, docs, step, segments)?;
        let len = rows.words.len();
        for tokens in [
            &[][..],
            &["half"],
            &["missing"],
            &["half", "most"],
            &["rare", "few"],
            &["rare", "most"],
            &["burst", "some"],
            &["half", "half"],
            &["rare", "rare", "half"],
            &["few", "missing", "half"],
            &["most", "half", "some"],
            &["some", "most", "some", "some"],
            &["half", "some", "burst", "rare", "most"],
            &["most", "half", "some", "few", "rare", "burst", "half"],
        ] {
            let tokens: Vec<_> = tokens.iter().copied().enumerate().collect();
            let terms: Vec<_> = tokens
                .iter()
                .map(|&(i, word)| (i, Term::from_field_text(rows.field, word)))
                .collect();
            let minima = (0..=tokens.len() as u32 + 1).map(MatchRule::AtLeast);
            let phrases = [0, 1, 3].map(|slop| MatchRule::Phrase { slop });
            for rule in minima.chain(phrases) {
                let case = format!("{docs} documents, {tokens:?}, {rule:?}");
                let mut expected = vec![0; len.div_ceil(64) + 1];
                for (i, row) in rows.words.iter().enumerate() {
                    if row.as_ref().is_some_and(|row| matches(row, &tokens, rule)) {
                        expected[i / 64] |= 1 << (i % 64);
                    }
                }
                let new =
                    || PreparedMatch::new(rows.searcher.clone(), rows.field, terms.clone(), rule);
                let mut query = new()?;
                let mut out = vec![0; expected.len()];
                assert!(query.match_into(0, None, &mut out, len)?);
                assert_eq!(out, expected, "{case}");

                // Ask for every row, half of them, one in 128 and one in 8192.
                for halvings in [0, 1, 7, 13] {
                    // Start anywhere and go up in ranges of any length, past the end.
                    let mut start = rng.gen_range(0..200);
                    while start < len + 100 {
                        let count = [1, 100, 1_000, 8_192, 12_345_usize][rng.gen_range(0..5)];
                        let mut want: Vec<u64> = (0..count.div_ceil(64))
                            .map(|_| {
                                (0..halvings).fold(u64::MAX, |word, _| word & rng.gen::<u64>())
                            })
                            .collect();
                        let last = want.last_mut().unwrap();
                        *last &= u64::MAX >> ((64 - count % 64) % 64);
                        *last |= u64::from(rng.gen::<bool>()) << ((count - 1) % 64);
                        let mut out = vec![0; want.len()];
                        assert!(query.match_into(start as u32, Some(&want), &mut out, count)?);
                        for i in 0..want.len() * 64 {
                            let hit = bit(&want, i) && bit(&expected, start + i);
                            assert_eq!(bit(&out, i), hit, "{case}, row {}", start + i);
                        }
                        // Sometimes read rows again, skip some, or start over.
                        match rng.gen_range(0..20) {
                            0 => continue,
                            1 => start -= start.min([1, 63][rng.gen_range(0..2)]),
                            2 => start += rng.gen_range(0..9_000),
                            3 => query = new()?,
                            _ => {}
                        }
                        start += count;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn contiguous_chunks_match_the_snapshot_without_touching_padding() -> tantivy::Result<()> {
    let rows = random_rows(&mut StdRng::seed_from_u64(57304), 10_000, 2, 2)?;
    let len = rows.words.len();
    let terms = vec![
        (0, Term::from_field_text(rows.field, "most")),
        (1, Term::from_field_text(rows.field, "half")),
    ];
    for rule in [
        MatchRule::AtLeast(1),
        MatchRule::AtLeast(2),
        MatchRule::Phrase { slop: 0 },
    ] {
        let mut query = PreparedMatch::new(rows.searcher.clone(), rows.field, terms.clone(), rule)?;
        let mut full = vec![0; len.div_ceil(64)];
        assert!(query.match_into(0, None, &mut full, len)?);
        assert!(query.match_into(0, None, &mut full, len - 2).is_err());
        let mut start = 0;
        for end in [1, 64, 129, 8260, 16452, len] {
            // Padding is deliberately set. Consecutive chunks can split a word.
            let size = end - start;
            let want = vec![u64::MAX; size.div_ceil(64)];
            let mut out = vec![0; want.len() + 1];
            out[want.len()] = 123;
            assert!(query.match_into(start as u32, Some(&want), &mut out, size)?);
            for i in 0..want.len() * 64 {
                assert_eq!(bit(&out, i), i < size && bit(&full, start + i));
            }
            assert_eq!(out[want.len()], 123);
            start = end;
        }
    }
    Ok(())
}

#[test]
fn queries_of_hundreds_of_words_count_every_token() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("text", TEXT);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
    // Row i holds the first i of 300 words.
    for row in 0..=300 {
        let words: Vec<_> = (0..row).map(|word| format!("w{word}")).collect();
        writer.add_document(doc!(field => words.join(" ")))?;
    }
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    // The first ten words are twice in the query.
    let terms: Vec<_> = (0..300)
        .chain(0..10)
        .map(|word| (0, Term::from_field_text(field, &format!("w{word}"))))
        .collect();
    for min in [2, 20, 21, 127, 128, 255, 256, 257, 309, 310, 311] {
        let rule = MatchRule::AtLeast(min);
        let mut query = PreparedMatch::new(searcher.clone(), field, terms.clone(), rule)?;
        let expected = |row: usize| row + row.min(10) >= min as usize;
        let mut all = [0; 5];
        assert!(query.match_into(0, None, &mut all, 301)?);
        let mut some = [0; 5];
        assert!(query.match_into(0, Some(&[0x5555_5555_5555_5555; 5]), &mut some, 301)?);
        for row in 0..320 {
            let expected = row <= 300 && expected(row);
            assert_eq!(bit(&all, row), expected, "min {min}, row {row}");
            assert_eq!(
                bit(&some, row),
                expected && row % 2 == 0,
                "min {min}, row {row}"
            );
        }
    }
    Ok(())
}

#[test]
fn ranges_only_add_bits_and_reject_unusable_input() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("text", TEXT);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    for text in ["red", "green", "red", "red"] {
        writer.add_document(doc!(field => text))?;
    }
    writer.commit()?;
    let red = vec![(0, Term::from_field_text(field, "red"))];
    let rule = MatchRule::AtLeast(1);
    let mut query = PreparedMatch::new(index.reader()?.searcher(), field, red.clone(), rule)?;
    let mut out = [8];
    assert!(query.match_into(0, Some(&[7, 0]), &mut [0; 2], 64).is_err());
    assert!(query.match_into(0, Some(&[]), &mut out, 64).is_err());
    assert!(query.match_into(0, None, &mut out, 3).is_err());
    assert!(query.match_into(0, None, &mut out, 65).is_err());
    assert!(query.match_into(1, None, &mut out, 4).is_err());
    assert!(query.match_into(0, Some(&[7]), &mut [], 3).is_err());
    assert_eq!(out, [8]);
    // Row 3 matches but is not wanted. Its bit was set before.
    assert!(query.match_into(0, Some(&[7]), &mut out, 3)?);
    assert_eq!(out, [8 | 5]);
    // Ranges past the last row, up to the end of all ids, and an empty one.
    let mut out = [0; 200];
    let end = TERMINATED - 200 * 64;
    for start in [4, 1 << 20, end] {
        assert!(query.match_into(start, Some(&[u64::MAX; 200]), &mut out, 200 * 64)?);
    }
    assert!(query
        .match_into(end + 1, Some(&[u64::MAX; 200]), &mut out, 200 * 64)
        .is_err());
    assert!(query.match_into(0, Some(&[]), &mut [], 0)?);
    assert_eq!(out, [0; 200]);

    // A second segment numbers its documents from zero as well.
    writer.add_document(doc!(field => "red"))?;
    writer.commit()?;
    let mut query = PreparedMatch::new(index.reader()?.searcher(), field, red, rule)?;
    assert!(!query.match_into(0, Some(&[1]), &mut out[..1], 1)?);
    assert!(query.match_into(0, None, &mut out, 64).is_err());
    assert_eq!(out, [0; 200]);
    Ok(())
}

#[test]
fn overlapping_segment_ids_respect_snapshot_deletes_and_never_mix_terms() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    schema.enable_user_specified_doc_id();
    let text = schema.add_text_field("text", TEXT_WITH_DOC_ID);
    let index = Index::create_in_ram(schema.build());
    for (shift, batch) in [
        (0, ["red", "red or blue remove", "green"]),
        (0, ["blue", "red", "red or blue"]),
        // Nothing matches here, but it has the highest ids and comes first.
        (1, ["green", "green", "green"]),
    ] {
        let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        // The last row of a window and one alone in the next.
        for (id, body) in [0, 8191, 8192].into_iter().zip(batch) {
            writer.add_document_with_doc_id(id + shift, doc!(text => body))?;
        }
        writer.commit()?;
        writer.wait_merging_threads()?;
    }
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    let old = index.reader()?.searcher();
    writer.delete_term(Term::from_field_text(text, "remove"));
    writer.commit()?;
    let new = index.reader()?.searcher();
    let terms = vec![
        (0, Term::from_field_text(text, "red")),
        (2, Term::from_field_text(text, "blue")),
    ];
    for (searcher, middle) in [(&old, 1u64), (&new, 0)] {
        for rule in [MatchRule::AtLeast(2), MatchRule::Phrase { slop: 0 }] {
            let mut query = PreparedMatch::new(searcher.clone(), text, terms.clone(), rule)?;
            let mut expected = [0; 129];
            expected[127] = middle << 63;
            expected[128] = 1;
            let mut want = [u64::MAX; 129];
            want[128] = 3;
            let mut words = [0; 129];
            assert!(query.match_into(0, Some(&want), &mut words, 8194)?);
            assert_eq!(words, expected);
            let mut full = [0; 129];
            assert!(query.match_into(0, None, &mut full, 8194)?);
            assert_eq!(full, expected);
        }
    }
    Ok(())
}

#[test]
fn invalid_fields_and_unavailable_positions_are_rejected() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let text = schema.add_text_field("text", TEXT);
    let raw = schema.add_text_field("raw", STRING);
    let stored = schema.add_text_field("stored", STORED);
    let index = Index::create_in_ram(schema.build());
    let searcher = index.reader()?.searcher();
    let token = (0, Term::from_field_text(raw, "blue"));
    let phrase = MatchRule::Phrase { slop: 0 };
    // A single token does not need positions. An empty snapshot is not an error.
    let mut query = PreparedMatch::new(searcher.clone(), raw, vec![token.clone(); 2], phrase)?;
    assert!(query.match_into(0, Some(&[1]), &mut [0], 1)?);
    assert!(query.match_into(0, None, &mut [], 0)?);
    assert!(PreparedMatch::new(searcher.clone(), text, vec![token.clone()], phrase).is_err());
    assert!(PreparedMatch::new(
        searcher.clone(),
        raw,
        vec![token.clone(), (1, token.1)],
        phrase
    )
    .is_err());
    for field in [stored, Field::from_field_id(9)] {
        assert!(PreparedMatch::new(searcher.clone(), field, vec![], phrase).is_err());
        let term = Term::from_field_text(field, "blue");
        let term_query = TermQuery::new(term.clone(), IndexRecordOption::Basic);
        assert!(searcher.search(&term_query, &Count).is_err());
        let phrase_query = PhraseQuery::new(vec![term.clone(), term]);
        assert!(searcher.search(&phrase_query, &Count).is_err());
    }
    Ok(())
}

fn mapped_index() -> tantivy::Result<(Index, IndexWriter, Field, Field)> {
    use tantivy::schema::FAST;
    let mut schema = Schema::builder();
    let text = schema.add_text_field("text", TEXT);
    let row = schema.add_i64_field("row", FAST);
    let index = Index::create_in_ram(schema.build());
    let writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    Ok((index, writer, text, row))
}

#[test]
fn mapped_rows_use_the_same_query_and_validate_output() -> tantivy::Result<()> {
    let (index, mut writer, text, row) = mapped_index()?;
    let terms = vec![
        (0, Term::from_field_text(text, "red")),
        (1, Term::from_field_text(text, "blue")),
    ];
    // The deleted row must not raise the minimum output length.
    writer.add_document(doc!(text => "red blue gone", row => 99i64))?;
    // One segment with a deleted row, then a second one.
    for (id, first) in [(64i64, 4), (3, 4 | 8)] {
        writer.add_document(doc!(text => "red blue", row => id))?;
        writer.delete_term(Term::from_field_text(text, "gone"));
        writer.commit()?;
        for rule in [MatchRule::AtLeast(2), MatchRule::Phrase { slop: 0 }] {
            let mut query =
                PreparedMatch::new(index.reader()?.searcher(), text, terms.clone(), rule)?
                    .with_row_id_field(row);
            let mut words = [4, 0];
            // Documents have no inverse mapping from rows.
            assert!(!query.match_into(0, Some(&[1, 0]), &mut words, 65)?);
            assert_eq!(words, [4, 0]);
            assert!(query.match_into(0, None, &mut words, 64).is_err());
            assert!(query.match_into(0, None, &mut words, 65)?);
            assert_eq!(words, [first, 1]);
            let mut query = query.with_row_id_field(Field::from_field_id(2));
            assert!(query.match_into(0, None, &mut words, 65).is_err());
        }
    }
    Ok(())
}

#[test]
fn mapped_rows_validate_the_snapshot_even_when_the_query_misses() -> tantivy::Result<()> {
    let (index, mut writer, text, row) = mapped_index()?;
    writer.add_document(doc!(text => "red fox", row => 0i64))?;
    writer.commit()?;
    writer.add_document(doc!(text => "blue", row => 64i64))?;
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 2);
    for (words, expected) in [
        ("red", [1, 0]),
        ("blue", [0, 1]),
        ("missing", [0, 0]),
        ("red fox", [1, 0]),
    ] {
        let terms = words
            .split_whitespace()
            .map(|word| Term::from_field_text(text, word))
            .enumerate()
            .collect();
        let mut query =
            PreparedMatch::new(searcher.clone(), text, terms, MatchRule::Phrase { slop: 0 })?
                .with_row_id_field(row);
        let mut short = [0];
        assert!(query.match_into(0, None, &mut short, 2).is_err(), "{words}");
        assert_eq!(short, [0]);
        let mut out = [0; 2];
        assert!(query.match_into(0, None, &mut out, 65)?);
        assert_eq!(out, expected);
    }
    Ok(())
}

#[test]
fn mapped_rows_validate_every_offset_of_each_live_document() -> tantivy::Result<()> {
    let (index, mut writer, text, row) = mapped_index()?;
    writer.add_document(doc!(text => "red", row => 0i64, row => 5i64))?;
    let query = || -> tantivy::Result<PreparedMatch> {
        let terms = vec![(0, Term::from_field_text(text, "red"))];
        Ok(PreparedMatch::new(
            index.reader()?.searcher(),
            text,
            terms,
            MatchRule::AtLeast(1),
        )?
        .with_row_id_field(row))
    };
    for invalid in [
        doc!(text => "invalid"),
        doc!(text => "invalid", row => 1i64, row => -1i64),
    ] {
        writer.add_document(invalid)?;
        writer.commit()?;
        assert!(query()?.match_into(0, None, &mut [0], 6).is_err());
        writer.delete_term(Term::from_field_text(text, "invalid"));
    }
    writer.commit()?;
    let mut out = [0];
    assert!(query()?.match_into(0, None, &mut out, 5).is_err());
    assert!(query()?.match_into(0, None, &mut out, 6)?);
    assert_eq!(out, [0b100001]);
    Ok(())
}
