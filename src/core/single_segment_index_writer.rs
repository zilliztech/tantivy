use crate::indexer::operation::AddOperation;
use crate::indexer::segment_updater::save_metas;
use crate::indexer::SegmentWriter;
use crate::{Directory, Document, Index, IndexMeta, Opstamp, Segment};

#[doc(hidden)]
pub struct SingleSegmentIndexWriter {
    segment_writer: SegmentWriter,
    segment: Segment,
    opstamp: Opstamp,
    failure: Option<crate::TantivyError>,
}

impl SingleSegmentIndexWriter {
    pub fn new(index: Index, mem_budget: usize) -> crate::Result<Self> {
        let segment = index.new_segment();
        let segment_writer = SegmentWriter::for_segment(mem_budget, segment.clone())?;
        Ok(Self {
            segment_writer,
            segment,
            opstamp: 0,
            failure: None,
        })
    }

    pub fn mem_usage(&self) -> usize {
        self.segment_writer.mem_usage()
    }

    pub fn add_document(&mut self, document: Document) -> crate::Result<()> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        let opstamp = self.opstamp;
        self.opstamp += 1;
        // A tokenization error may follow postings from an earlier field of
        // this document. Never reuse its doc ID or publish a partial segment.
        let result = self
            .segment_writer
            .add_document(AddOperation { opstamp, document });
        if let Err(error) = &result {
            self.failure = Some(error.clone());
        }
        result
    }

    pub fn finalize(self) -> crate::Result<Index> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let max_doc = self.segment_writer.max_doc();
        self.segment_writer.finalize()?;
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
    }
}
