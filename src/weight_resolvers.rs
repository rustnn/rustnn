//! File-backed weight resolution into caller-owned host staging slices.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use crate::error::{GraphBuilderError, GraphError, Result};
use crate::graph::{ConstantReference, ResolveRequest, ResolveResponse, ResolveWeights};

/// Opens files on demand and caches their handles for subsequent range reads.
/// The backend owns the destination allocations and decides when they can be reused.
#[derive(Debug)]
pub(crate) struct FileResolver {
    files: Mutex<HashMap<PathBuf, File>>,
    cancelled: AtomicBool,
}

fn invalid(message: impl Into<String>) -> crate::error::Error {
    GraphBuilderError::InconsistentGraphInfo {
        message: message.into(),
    }
    .into()
}

impl FileResolver {
    fn resolve(&self, request: &ResolveRequest<'_>) -> Result<()> {
        let ConstantReference::FileRef(reference) = &request.const_ref else {
            return Err(invalid("FileResolver requires a FileRef"));
        };
        let end = request
            .offset
            .checked_add(request.size)
            .ok_or_else(|| invalid("Weight request range overflow"))?;
        if end > reference.len {
            return Err(invalid("Weight request range exceeds FileRef size"));
        }
        let offset = reference
            .offset
            .checked_add(request.offset)
            .ok_or_else(|| invalid("Weight file offset overflow"))?;
        let mut files = self
            .files
            .lock()
            .map_err(|_| invalid("Weight file cache lock poisoned"))?;
        let file = match files.entry(reference.path.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let file = File::open(&reference.path)
                    .map_err(|error| GraphError::io(&reference.path, error))?;
                entry.insert(file)
            }
        };
        let file_end = reference
            .offset
            .checked_add(reference.len)
            .ok_or_else(|| invalid("FileRef range overflow"))?;
        let file_len = file
            .metadata()
            .map_err(|error| GraphError::io(&reference.path, error))?
            .len();
        if file_end as u64 > file_len {
            return Err(GraphError::io(
                &reference.path,
                std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "FileRef exceeds file size",
                ),
            )
            .into());
        }
        let mut dst = request
            .dst
            .write()
            .map_err(|_| invalid("Weight staging buffer lock poisoned"))?;
        let dst = dst
            .get_mut(..request.size)
            .ok_or_else(|| invalid("Weight range exceeds staging buffer size"))?;
        file.seek(SeekFrom::Start(offset as u64))
            .and_then(|_| file.read_exact(dst))
            .map_err(|error| GraphError::io(&reference.path, error))?;
        Ok(())
    }
}

impl<'backend> ResolveWeights<'backend> for FileResolver {
    fn new() -> Result<Self> {
        Ok(Self {
            files: Mutex::new(HashMap::new()),
            cancelled: AtomicBool::new(false),
        })
    }

    fn start_resolving(
        &self,
        request_recv: Receiver<ResolveRequest<'backend>>,
        response_sender: Sender<ResolveResponse<'backend>>,
    ) -> Result<()> {
        while !self.cancelled.load(Ordering::Acquire) {
            let request = match request_recv.recv_timeout(Duration::from_millis(50)) {
                Ok(request) => request,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let result = self.resolve(&request);
            if response_sender
                .send(ResolveResponse {
                    id: request.id,
                    dst: request.dst,
                    offset: request.offset,
                    size: request.size,
                    result,
                })
                .is_err()
            {
                break;
            }
        }
        Ok(())
    }

    fn cancel(&self) -> Result<()> {
        self.cancelled.store(true, Ordering::Release);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.files
            .get_mut()
            .map_err(|_| invalid("Weight file cache lock poisoned"))?
            .clear();
        Ok(())
    }
}
