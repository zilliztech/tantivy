use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use tantivy::schema::{Schema, TEXT};
use tantivy::tokenizer::{SimpleTokenStream, SimpleTokenizer, TokenStreamResult, Tokenizer};
use tantivy::{doc, Index, IndexWriter, TantivyError, Term};

#[derive(Clone, Default)]
struct FailingTokenizer {
    inner: SimpleTokenizer,
    failed: Arc<(Mutex<bool>, Condvar)>,
}

impl Tokenizer for FailingTokenizer {
    type TokenStream<'a> = SimpleTokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        self.inner.token_stream(text)
    }

    fn token_stream_v2<'a>(
        &'a mut self,
        text: &'a str,
    ) -> TokenStreamResult<Self::TokenStream<'a>> {
        let (failed, ready) = &*self.failed;
        if text == "bad" {
            *failed.lock().unwrap() = true;
            ready.notify_one();
            return Err("injected failure".into());
        }
        if text == "partial" {
            // Make a different worker take the bad document without blocking
            // a runtime thread that could be holding the other worker's task.
            tokio::task::block_in_place(|| {
                let (seen, _) = ready
                    .wait_timeout_while(failed.lock().unwrap(), Duration::from_secs(10), |v| !*v)
                    .unwrap();
                assert!(*seen, "second worker did not receive its document");
            });
        }
        self.inner.token_stream_v2(text)
    }
}

#[test]
fn worker_failure_requires_rollback_before_commit() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("body", TEXT);
    let index = Index::create_in_ram(schema.build());
    index
        .tokenizers()
        .register("default", FailingTokenizer::default());
    let mut writer: IndexWriter = index.writer_with_num_threads(2, 32_000_000)?;
    writer.add_document(doc!(field => "before"))?;
    writer.commit()?;

    writer.add_document(doc!(field => "partial"))?;
    writer.add_document(doc!(field => "bad"))?;
    for _ in 0..2 {
        assert!(matches!(
            writer.commit(),
            Err(TantivyError::InternalError(msg)) if msg.contains("injected failure")
        ));
    }
    assert!(writer.add_document(doc!(field => "rejected")).is_err());
    assert_eq!(index.reader()?.searcher().num_docs(), 1);

    writer.rollback()?;
    writer.add_document(doc!(field => "after"))?;
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.num_docs(), 2);
    for word in ["before", "after"] {
        assert_eq!(searcher.doc_freq(&Term::from_field_text(field, word))?, 1);
    }
    for word in ["partial", "bad", "rejected"] {
        assert_eq!(searcher.doc_freq(&Term::from_field_text(field, word))?, 0);
    }
    Ok(())
}

#[test]
fn single_segment_cannot_publish_a_failed_document() -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("body", TEXT);
    let index = Index::create_in_ram(schema.build());
    index
        .tokenizers()
        .register("default", FailingTokenizer::default());
    let mut writer: tantivy::SingleSegmentIndexWriter =
        tantivy::SingleSegmentIndexWriter::new(index.clone(), 16_000_000)?;
    let document = doc!(field => "ok", field => "bad");
    assert!(matches!(
        writer.add_document(document),
        Err(TantivyError::InternalError(_))
    ));
    assert!(writer.add_document(doc!(field => "later")).is_err());
    assert!(
        matches!(writer.finalize(), Err(TantivyError::InternalError(msg)) if msg.contains("injected failure"))
    );
    assert_eq!(index.reader()?.searcher().num_docs(), 0);
    Ok(())
}

#[test]
fn query_tokenizer_failure_is_not_a_syntax_error() {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("body", TEXT);
    let index = Index::create_in_ram(schema.build());
    index
        .tokenizers()
        .register("default", FailingTokenizer::default());
    let parser = tantivy::query::QueryParser::for_index(&index, vec![field]);
    let error = parser.parse_query("bad").unwrap_err();
    assert!(
        matches!(error, tantivy::query::QueryParserError::UnsupportedQuery(msg) if msg.contains("injected failure"))
    );
}
