use std::collections::HashMap;
use std::sync::Arc;

use super::{PhraseWeight, RepeatedPhraseWeight};
use crate::query::bm25::Bm25Weight;
use crate::query::{EnableScoring, Query, Weight};
use crate::schema::{Field, IndexRecordOption, Term};

/// `PhraseQuery` matches a specific sequence of words.
///
/// For instance, the phrase query for `"part time"` will match
/// the sentence:
///
/// **Alan just got a part time job.**
///
/// On the other hand it will not match the sentence.
///
/// **This is my favorite part of the job.**
///
/// [Slop](PhraseQuery::set_slop) allows leniency in term proximity
/// for some performance trade-off.
///
/// Using a `PhraseQuery` on a field requires positions
/// to be indexed for this field.
#[derive(Clone, Debug)]
pub struct PhraseQuery {
    field: Field,
    phrase_terms: Vec<(usize, Term)>,
    slop: u32,
    // Query terms are immutable; clones and segment weights can share their occurrence IDs.
    repeated_term_ids: Option<Arc<[usize]>>,
}

impl PhraseQuery {
    /// Creates a new `PhraseQuery` given a list of terms.
    ///
    /// There must be at least two terms, and all terms
    /// must belong to the same field.
    /// Offset for each term will be same as index in the Vector
    pub fn new(terms: Vec<Term>) -> PhraseQuery {
        let terms_with_offset = terms.into_iter().enumerate().collect();
        PhraseQuery::new_with_offset(terms_with_offset)
    }

    /// Creates a new `PhraseQuery` given a list of terms and their offsets.
    ///
    /// Can be used to provide custom offset for each term.
    pub fn new_with_offset(terms: Vec<(usize, Term)>) -> PhraseQuery {
        PhraseQuery::new_with_offset_and_slop(terms, 0)
    }

    /// Creates a new `PhraseQuery` given a list of terms, their offsets and a slop
    pub fn new_with_offset_and_slop(mut terms: Vec<(usize, Term)>, slop: u32) -> PhraseQuery {
        assert!(
            terms.len() > 1,
            "A phrase query is required to have strictly more than one term."
        );
        terms.sort_by_key(|&(offset, _)| offset);
        let field = terms[0].1.field();
        assert!(
            terms[1..].iter().all(|term| term.1.field() == field),
            "All terms from a phrase query must belong to the same field"
        );
        let repeated_term_ids = {
            let mut term_ids = HashMap::new();
            let occurrence_ids = terms
                .iter()
                .enumerate()
                .map(|(index, (_, term))| *term_ids.entry(term).or_insert(index))
                .collect::<Vec<_>>();
            (term_ids.len() < terms.len()).then(|| Arc::from(occurrence_ids))
        };
        PhraseQuery {
            field,
            phrase_terms: terms,
            slop,
            repeated_term_ids,
        }
    }

    /// Slop allowed for the phrase.
    ///
    /// The query will match if its terms are separated by `slop` terms at most.
    /// The slop can be considered a budget between all terms.
    /// E.g. "A B C" with slop 1 allows "A X B C", "A B X C", but not "A X B X C".
    ///
    /// Transposition costs 2, e.g. "A B" with slop 1 will not match "B A" but it would with slop 2
    /// Transposition is not a special case, in the example above A is moved 1 position and B is
    /// moved 1 position, so the slop is 2.
    ///
    /// As a result slop works in both directions, so the order of the terms may changed as long as
    /// they respect the slop.
    ///
    /// By default the slop is 0 meaning query terms need to be adjacent.
    pub fn set_slop(&mut self, value: u32) {
        self.slop = value;
    }

    /// The [`Field`] this `PhraseQuery` is targeting.
    pub fn field(&self) -> Field {
        self.field
    }

    /// `Term`s in the phrase without the associated offsets.
    pub fn phrase_terms(&self) -> Vec<Term> {
        self.phrase_terms
            .iter()
            .map(|(_, term)| term.clone())
            .collect::<Vec<Term>>()
    }

    /// Returns the [`PhraseWeight`] for the given phrase query given a specific `searcher`.
    ///
    /// This function is the same as [`Query::weight()`] except it returns
    /// a specialized type [`PhraseWeight`] instead of a Boxed trait.
    pub(crate) fn phrase_weight(
        &self,
        enable_scoring: EnableScoring<'_>,
    ) -> crate::Result<PhraseWeight> {
        let schema = enable_scoring.schema();
        let field_entry = schema.indexed_field_entry(self.field)?;
        let has_positions = field_entry
            .field_type()
            .get_index_record_option()
            .map(IndexRecordOption::has_positions)
            .unwrap_or(false);
        if !has_positions {
            let field_name = field_entry.name();
            return Err(crate::TantivyError::SchemaError(format!(
                "Applied phrase query on field {field_name:?}, which does not have positions \
                 indexed"
            )));
        }
        let terms = self.phrase_terms();
        let bm25_weight_opt = match enable_scoring {
            EnableScoring::Enabled {
                statistics_provider,
                ..
            } => Some(Bm25Weight::for_terms(statistics_provider, &terms)?),
            EnableScoring::Disabled { .. } => None,
        };
        let mut weight = PhraseWeight::new(self.phrase_terms.clone(), bm25_weight_opt);
        if self.slop > 0 {
            weight.slop(self.slop);
        }
        Ok(weight)
    }
}

impl Query for PhraseQuery {
    /// Create the weight associated with a query.
    ///
    /// See [`Weight`].
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> crate::Result<Box<dyn Weight>> {
        if let (EnableScoring::Disabled { .. }, Some(term_ids)) =
            (&enable_scoring, &self.repeated_term_ids)
        {
            // Reuse `phrase_weight` for the schema validation shared by all phrase queries.
            self.phrase_weight(enable_scoring)?;
            return Ok(Box::new(RepeatedPhraseWeight::new(
                self.phrase_terms.clone(),
                Arc::clone(term_ids),
                self.slop,
            )));
        }
        let phrase_weight = self.phrase_weight(enable_scoring)?;
        Ok(Box::new(phrase_weight))
    }

    fn query_terms<'a>(&'a self, visitor: &mut dyn FnMut(&'a Term, bool)) {
        for (_, term) in &self.phrase_terms {
            visitor(term, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use itertools::Itertools;

    use super::PhraseQuery;
    use crate::collector::DocSetCollector;
    use crate::schema::{Schema, TEXT_WITH_DOC_ID};
    use crate::{Index, Term};

    #[test]
    fn test_repeated_term_ids_are_shared_by_query_clones() {
        let mut builder = Schema::builder();
        let field = builder.add_text_field("text", TEXT_WITH_DOC_ID);
        let term = |text| Term::from_field_text(field, text);
        let query = PhraseQuery::new_with_offset(vec![
            (4, term("a")),
            (0, term("b")),
            (2, term("a")),
            (5, term("b")),
        ]);
        let mut cloned = query.clone();
        cloned.set_slop(3);
        let ids = query.repeated_term_ids.as_ref().unwrap();
        assert_eq!(&**ids, &[0, 1, 1, 0]);
        assert!(Arc::ptr_eq(ids, cloned.repeated_term_ids.as_ref().unwrap()));
        assert!(PhraseQuery::new(vec![term("a"), term("b")])
            .repeated_term_ids
            .is_none());
    }

    #[test]
    fn test_phrase_match() {
        let mut schema_builder = Schema::builder();
        let text = schema_builder.add_text_field("text", TEXT_WITH_DOC_ID);
        schema_builder.enable_user_specified_doc_id();
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema.clone());

        let mut index_writer = index.writer(50_000_000).unwrap();
        index_writer
            .add_document_with_doc_id(
                0,
                doc!(
                    text => "boxing skiing"
                ),
            )
            .unwrap();

        index_writer
            .add_document_with_doc_id(
                1,
                doc!(
                    text => "skiing boxing"
                ),
            )
            .unwrap();

        index_writer.commit().unwrap();

        let searcher = index.reader().unwrap().searcher();
        let terms = vec![
            Term::from_field_text(text, "boxing"),
            Term::from_field_text(text, "skiing"),
        ];

        for (slop, &expected_doc_count) in [0, 1, 2].into_iter().zip(&[1, 1, 2]) {
            let query = PhraseQuery::new_with_offset_and_slop(
                terms.clone().into_iter().enumerate().collect_vec(),
                slop,
            );
            let res = searcher.search(&query, &DocSetCollector {}).unwrap();
            assert!(res.len() == expected_doc_count);
        }
    }
}
