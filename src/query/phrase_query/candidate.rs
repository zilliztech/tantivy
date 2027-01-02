use smallvec::SmallVec;

use super::phrase_scorer::PhraseMatcher;
use super::repeated_phrase_scorer::RepeatedPhraseMatcher;
use crate::postings::{Postings, SegmentPostings};
use crate::{DocId, TERMINATED};

/// Keep the original posting buffer in document-frequency order. Moving each
/// list through an intersection would also copy its block and position decoders.
pub(crate) struct CandidatePhrase<P: Postings = SegmentPostings> {
    lists: Vec<P>,
    matcher: Box<Matcher>,
}

enum Matcher {
    Simple {
        offsets: SmallVec<[u32; 4]>,
        positions: PhraseMatcher,
    },
    Repeated(RepeatedPhraseMatcher),
}

impl<P: Postings> CandidatePhrase<P> {
    /// One list per unique term, with all its offsets in the phrase.
    pub(crate) fn new<'a>(
        lists: Vec<P>,
        offsets: impl Iterator<Item = &'a [usize]> + Clone,
        slop: u32,
    ) -> Self {
        debug_assert_eq!(lists.len(), offsets.clone().count());
        let last = offsets.clone().flatten().copied().max().unwrap();
        let matcher = if offsets.clone().any(|positions| positions.len() > 1) {
            Matcher::Repeated(RepeatedPhraseMatcher::for_candidates(offsets, last, slop))
        } else {
            Matcher::Simple {
                offsets: offsets
                    .map(|positions| (last - positions[0]) as u32)
                    .collect(),
                positions: PhraseMatcher::new(lists.len(), slop, 0),
            }
        };
        Self {
            lists,
            matcher: Box::new(matcher),
        }
    }

    /// Targets must be nondecreasing. A returned document greater than the
    /// candidate is a lower bound, not necessarily a phrase match.
    pub(crate) fn check(&mut self, target: DocId) -> (DocId, bool) {
        // A window can reach beyond the highest document id.
        if target >= TERMINATED {
            return (TERMINATED, false);
        }
        for list in &mut self.lists {
            let mut doc = list.doc();
            // The next posting is close if most rows are wanted.
            for _ in 0..4 {
                if doc >= target {
                    break;
                }
                doc = list.advance();
            }
            if doc < target {
                doc = list.seek(target);
            }
            if doc != target {
                return (doc, false);
            }
        }
        let hit = match self.matcher.as_mut() {
            Matcher::Simple { offsets, positions } => positions.phrase_exists(|i, out| {
                self.lists[i].positions_with_offset(offsets[i], out);
            }),
            Matcher::Repeated(matcher) => matcher.matches_candidates(&mut self.lists),
        };
        (target, hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DocSet;

    // Every hundredth document. Decoding positions outside of the two aligned
    // candidates fails immediately.
    struct Probe {
        doc: DocId,
        term: u32,
        repeated: bool,
    }

    impl DocSet for Probe {
        fn doc(&self) -> DocId {
            self.doc
        }

        fn size_hint(&self) -> u32 {
            10_000
        }

        fn advance(&mut self) -> DocId {
            self.seek(self.doc + 1)
        }

        fn seek(&mut self, target: DocId) -> DocId {
            assert!(target > self.doc);
            self.doc = target.next_multiple_of(100);
            self.doc
        }
    }

    impl Postings for Probe {
        fn term_freq(&self) -> u32 {
            if self.repeated {
                2
            } else {
                1
            }
        }

        fn append_positions_with_offset(&mut self, offset: u32, out: &mut Vec<u32>) {
            let distance = match self.doc {
                1_000 => 3,
                9_000 => 2,
                doc => panic!("read positions for non-candidate {doc}"),
            };
            out.push(offset + self.term * distance);
            if self.repeated {
                out.push(offset + distance);
            }
        }
    }

    #[test]
    fn checks_only_requested_candidates() {
        for repeated in [false, true] {
            let probe = |term| Probe {
                doc: 0,
                term,
                repeated,
            };
            let lists = if repeated {
                vec![probe(0)]
            } else {
                vec![probe(0), probe(1)]
            };
            let offsets = if repeated {
                vec![&[0, 1][..]]
            } else {
                vec![&[0][..], &[1][..]]
            };
            let mut phrase = CandidatePhrase::new(lists, offsets.into_iter(), 1);
            assert_eq!(phrase.check(50), (100, false));
            assert_eq!(phrase.check(51), (100, false));
            assert_eq!(phrase.check(1_000), (1_000, false));
            assert_eq!(phrase.check(9_000), (9_000, true));
            assert_eq!(phrase.check(9_000), (9_000, true));
            assert_eq!(phrase.check(TERMINATED), (TERMINATED, false));
        }
    }
}
