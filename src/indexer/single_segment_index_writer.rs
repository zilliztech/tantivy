use std::marker::PhantomData;
use std::sync::Arc;

use once_cell::sync::OnceCell;
use tokio::task::JoinHandle;

use super::index_writer::{error_in_index_worker_thread, SingletonIndexWriterOptions};
use super::pool::{get_tokio_indexing_worker_pool, init_pool};
use crate::indexer::operation::AddOperation;
use crate::indexer::segment_updater::save_metas;
use crate::indexer::SegmentWriter;
use crate::schema::document::Document;
use crate::{Directory, Index, IndexMeta, Segment, TantivyDocument, TantivyError};

#[doc(hidden)]
pub struct SingleSegmentIndexWriter<D: Document = TantivyDocument> {
    segment: Segment,
    tx: Arc<async_channel::Sender<D>>,
    failure: Arc<OnceCell<TantivyError>>,
    join_handle: JoinHandle<crate::Result<SegmentWriter>>,
    _phantom: PhantomData<D>,
}

impl<D: Document> SingleSegmentIndexWriter<D> {
    pub fn new(index: Index, mem_budget: usize) -> crate::Result<Self> {
        let config = SingletonIndexWriterOptions::default();
        init_pool(config);

        let segment = index.new_segment();
        let mut segment_writer = SegmentWriter::for_segment(mem_budget, segment.clone())?;
        let (tx, rx) = async_channel::unbounded();
        let failure = Arc::new(OnceCell::new());
        let worker_failure = Arc::clone(&failure);
        let join_handle = get_tokio_indexing_worker_pool().spawn(async move {
            let mut opstamp = 0;
            while let Ok(document) = rx.recv().await {
                if let Err(err) = segment_writer
                    .add_document(AddOperation {
                        opstamp,
                        document,
                        doc_id: None,
                    })
                    .await
                {
                    // Publish the cause before closing the queue. A failed send
                    // must see the same error that finalize gets from the join.
                    let _ = worker_failure.set(err.clone());
                    rx.close();
                    return Err(err);
                }
                opstamp += 1;
            }
            Ok(segment_writer)
        });
        Ok(Self {
            segment,
            tx: Arc::new(tx),
            failure,
            join_handle,
            _phantom: PhantomData,
        })
    }

    pub fn add_document(&mut self, document: D) -> crate::Result<()> {
        if let Some(err) = self.failure.get() {
            return Err(err.clone());
        }
        let tx = self.tx.clone();
        if get_tokio_indexing_worker_pool()
            .block_on(async move { tx.send(document).await })
            .is_ok()
        {
            return Ok(());
        }
        Err(self.failure.get().cloned().unwrap_or_else(|| {
            error_in_index_worker_thread("Single-segment indexing worker stopped")
        }))
    }

    pub fn finalize(self) -> crate::Result<Index> {
        get_tokio_indexing_worker_pool().block_on(async {
            self.tx.close();
            let segment_writer = self
                .join_handle
                .await
                .map_err(|_| error_in_index_worker_thread("Worker thread panicked."))??;

            let max_doc = segment_writer.max_doc();
            segment_writer.finalize().await?;
            let segment: Segment = self.segment.with_max_doc(max_doc);
            let index = segment.index();
            let index_meta = IndexMeta {
                index_settings: index.settings().clone(),
                segments: vec![segment.meta().clone()],
                schema: index.schema(),
                opstamp: 0,
                payload: None,
            };
            save_metas(&index_meta, index.directory())?;
            index.directory().sync_directory()?;
            Ok(segment.index().clone())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::SingleSegmentIndexWriter;
    use crate::schema::{Schema, TEXT};
    use crate::tokenizer::{SimpleTokenStream, SimpleTokenizer, TokenStreamResult, Tokenizer};
    use crate::{doc, Index, TantivyError};

    #[derive(Clone, Default)]
    struct FailingTokenizer(SimpleTokenizer);

    impl Tokenizer for FailingTokenizer {
        type TokenStream<'a> = SimpleTokenStream<'a>;

        fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
            self.0.token_stream(text)
        }

        fn token_stream_v2<'a>(
            &'a mut self,
            text: &'a str,
        ) -> TokenStreamResult<Self::TokenStream<'a>> {
            if text == "bad" {
                return Err("injected tokenizer failure".into());
            }
            Ok(self.token_stream(text))
        }
    }

    #[test]
    fn failed_worker_preserves_error_on_add_and_finalize() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let field = schema.add_text_field("body", TEXT);
        let index = Index::create_in_ram(schema.build());
        index
            .tokenizers()
            .register("default", FailingTokenizer::default());
        let mut writer: SingleSegmentIndexWriter =
            SingleSegmentIndexWriter::new(index.clone(), 16_000_000)?;
        writer.add_document(doc!(field => "bad"))?;

        // A successful send only means the document was queued. Wait until
        // the worker has actually stopped accepting documents.
        let start = Instant::now();
        while !writer.tx.is_closed() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "worker did not stop"
            );
            std::thread::yield_now();
        }
        let expected = "Tokenization failed: injected tokenizer failure";
        for _ in 0..2 {
            let err = writer.add_document(doc!(field => "ok")).unwrap_err();
            assert!(
                matches!(&err, TantivyError::InternalError(msg) if msg == expected),
                "{err:?}"
            );
        }
        assert!(
            matches!(writer.finalize(), Err(TantivyError::InternalError(msg)) if msg == expected)
        );
        assert_eq!(index.reader()?.searcher().num_docs(), 0);
        Ok(())
    }
}
