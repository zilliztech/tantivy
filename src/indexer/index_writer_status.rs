use std::sync::{Arc, RwLock};

use once_cell::sync::OnceCell;

use super::AddBatchReceiver;
use crate::schema::document::Document;
use crate::{TantivyDocument, TantivyError};

#[derive(Clone)]
pub(crate) struct IndexWriterStatus<D: Document = TantivyDocument> {
    inner: Arc<Inner<D>>,
}

impl<D: Document> IndexWriterStatus<D> {
    /// Keep the first worker failure until rollback replaces this writer.
    pub fn failure(&self) -> Option<TantivyError> {
        self.inner.failure.get().cloned()
    }

    /// Returns a copy of the operation receiver.
    /// If the index writer was killed, returns `None`.
    pub fn operation_receiver(&self) -> Option<AddBatchReceiver<D>> {
        let rlock = self
            .inner
            .receive_channel
            .read()
            .expect("This lock should never be poisoned");
        rlock.as_ref().cloned()
    }

    /// Create an index writer bomb.
    /// If dropped, the index writer status will be killed.
    pub(crate) fn create_bomb(&self) -> IndexWriterBomb<D> {
        IndexWriterBomb {
            inner: Some(self.inner.clone()),
        }
    }
}

struct Inner<D: Document> {
    failure: OnceCell<TantivyError>,
    receive_channel: RwLock<Option<AddBatchReceiver<D>>>,
}

impl<D: Document> Inner<D> {
    fn kill(&self, error: TantivyError) {
        let _ = self.failure.set(error);
        if let Some(receiver) = self
            .receive_channel
            .write()
            .expect("This lock should never be poisoned")
            .take()
        {
            // Other workers may still hold receivers. Wake blocked producers now.
            receiver.close();
        }
    }
}

impl<D: Document> From<AddBatchReceiver<D>> for IndexWriterStatus<D> {
    fn from(receiver: AddBatchReceiver<D>) -> Self {
        IndexWriterStatus {
            inner: Arc::new(Inner {
                failure: OnceCell::new(),
                receive_channel: RwLock::new(Some(receiver)),
            }),
        }
    }
}

/// If dropped, the index writer will be killed.
/// To prevent this, clients can call `.defuse()`.
pub(crate) struct IndexWriterBomb<D: Document> {
    inner: Option<Arc<Inner<D>>>,
}

impl<D: Document> IndexWriterBomb<D> {
    pub fn fail(mut self, error: TantivyError) {
        if let Some(inner) = self.inner.take() {
            inner.kill(error);
        }
    }

    /// Defuses the bomb.
    ///
    /// This is the only way to drop the bomb without killing
    /// the index writer.
    pub fn defuse(mut self) {
        self.inner = None;
    }
}

impl<D: Document> Drop for IndexWriterBomb<D> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            inner.kill(TantivyError::ErrorInThread(
                "Indexing worker panicked or was cancelled.".to_string(),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem;

    use async_channel as channel;

    use super::IndexWriterStatus;

    #[test]
    fn test_bomb_goes_boom() {
        let (_tx, rx) = channel::bounded(10);
        let index_writer_status: IndexWriterStatus = IndexWriterStatus::from(rx);
        assert!(index_writer_status.operation_receiver().is_some());
        let bomb = index_writer_status.create_bomb();
        assert!(index_writer_status.operation_receiver().is_some());
        mem::drop(bomb);
        // boom!
        assert!(index_writer_status.operation_receiver().is_none());
    }

    #[test]
    fn failure_wakes_blocked_sender_with_another_receiver_alive() {
        use std::future::Future;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::task::{Context, Poll, Wake, Waker};

        struct Signal(AtomicBool);
        impl Wake for Signal {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let (tx, rx) = channel::bounded(1);
        let status: IndexWriterStatus = IndexWriterStatus::from(rx);
        let other_worker = status.operation_receiver().unwrap();
        assert!(tx.try_send(Default::default()).is_ok());
        let mut send = Box::pin(tx.send(Default::default()));
        let signal = Arc::new(Signal(AtomicBool::new(false)));
        let waker = Waker::from(signal.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(send.as_mut().poll(&mut cx).is_pending());

        status
            .create_bomb()
            .fail(crate::TantivyError::InternalError("bad".into()));
        assert!(signal.0.load(Ordering::SeqCst));
        assert!(matches!(send.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
        assert!(other_worker.is_closed());
    }

    #[test]
    fn test_bomb_defused() {
        let (_tx, rx) = channel::bounded(10);
        let index_writer_status: IndexWriterStatus = IndexWriterStatus::from(rx);
        assert!(index_writer_status.operation_receiver().is_some());
        let bomb = index_writer_status.create_bomb();
        bomb.defuse();
        assert!(index_writer_status.operation_receiver().is_some());
    }
}
