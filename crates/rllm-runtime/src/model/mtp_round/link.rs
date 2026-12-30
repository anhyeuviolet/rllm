//! One context per thread. Only the owner of the pinned buffer can use it.
use super::*;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};

enum Request {
    Hidden(usize, usize),
    Tokens(usize),
    Reset(usize, usize),
    Verify(usize, Vec<u32>, usize),
}

type Parcel = (Request, PinnedHostBuf);
const LOAD: Duration = Duration::from_secs(300);
const EXCHANGE: Duration = Duration::from_secs(30);

pub(super) struct Link {
    loaded: Sender<()>,
    deadline: Instant,
    send: Sender<Parcel>,
    back: Receiver<PinnedHostBuf>,
    host: Option<PinnedHostBuf>,
    #[cfg(test)]
    pub(super) bytes: [usize; 2],
}

fn disconnected<T>(_: T) -> RuntimeError {
    invalid("draft transfer thread stopped")
}

// Returning into a scoped join would wait forever for a stuck CUDA call.
pub(super) fn wait<T>(rx: &Receiver<T>) -> Option<T> {
    receive(rx, EXCHANGE, EXCHANGE)
}

fn receive<T>(rx: &Receiver<T>, remaining: Duration, limit: Duration) -> Option<T> {
    match rx.recv_timeout(remaining) {
        Ok(value) => Some(value),
        Err(RecvTimeoutError::Disconnected) => None,
        Err(RecvTimeoutError::Timeout) => {
            eprintln!("benchmark thread timed out after {} s", limit.as_secs());
            std::process::exit(1)
        }
    }
}

struct Primary {
    loaded: Receiver<()>,
    deadline: Instant,
    requests: Receiver<Parcel>,
    reply: Sender<PinnedHostBuf>,
}

fn pair() -> (Primary, Link) {
    let deadline = Instant::now() + LOAD;
    let (loaded, ready) = channel();
    let (send, requests) = channel();
    let (reply, back) = channel();
    (
        Primary {
            requests,
            reply,
            loaded: ready,
            deadline,
        },
        Link {
            loaded,
            deadline,
            send,
            back,
            host: None,
            #[cfg(test)]
            bytes: [0; 2],
        },
    )
}

pub(super) fn words(host: &PinnedHostBuf, count: usize) -> Vec<u32> {
    host.as_slice()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_ne_bytes(b))
        .collect()
}

impl Primary {
    fn serve(
        self,
        primary: Arc<CudaContext>,
        mut verify: Option<(&mut Model<'_>, &mut verify::Bank)>,
    ) -> Result<()> {
        rllm_cuda::context::bind(&primary)?;
        let stream = primary.new_stream()?;
        let len = PREFILL_CHUNK * WIDTH;
        room(&primary, len * 2 + MIB)?;
        let hidden = stream.clone_htod(&seed(len))?;
        let tokens = stream.clone_htod(&[u32::MAX; 12])?;
        let host = PinnedHostBuf::new(&primary, len * 2)?;
        self.reply.send(host).map_err(disconnected)?;
        if receive(
            &self.loaded,
            self.deadline.saturating_duration_since(Instant::now()),
            LOAD,
        )
        .is_none()
        {
            return Ok(());
        }
        while let Some((request, mut host)) = wait(&self.requests) {
            match request {
                Request::Hidden(offset, bytes) => {
                    assert!(offset + bytes <= len * 2);
                    memcpy_dtoh_async(
                        host.as_mut_ptr(),
                        hidden.device_ptr(&stream).0 + offset as u64,
                        bytes,
                        &stream,
                    )?;
                    stream.synchronize()?;
                }
                Request::Tokens(count) => {
                    assert!(count <= tokens.len());
                    memcpy_htod_async(
                        tokens.device_ptr(&stream).0,
                        host.as_ptr(),
                        count * 4,
                        &stream,
                    )?;
                    stream.synchronize()?;
                    #[cfg(test)]
                    assert_eq!(
                        stream.clone_dtoh(&tokens.slice(..count))?,
                        words(&host, count),
                        "primary token upload"
                    );
                }
                Request::Reset(past, n) => {
                    let (model, bank) = verify.as_mut().ok_or_else(|| invalid("no verifier"))?;
                    bank.reset(model, past, n)?;
                }
                Request::Verify(past, first, count) => {
                    let (model, bank) = verify.as_mut().ok_or_else(|| invalid("no verifier"))?;
                    // Feed the pinned words to the server's own StepInput upload.
                    bank.verify(model, past, &first, &words(&host, count))?;
                }
            }
            self.reply.send(host).map_err(disconnected)?;
        }
        Ok(())
    }
}

pub(super) fn peer(
    model: &mut Model<'_>,
    bank: Option<&mut verify::Bank>,
    f: impl FnOnce(&mut Link) -> Result<()> + Send,
) -> Result<()> {
    let (primary, mut link) = pair();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || f(&mut link));
        let served = primary.serve(model.stream.context().clone(), bank.map(|b| (model, b)));
        let result = worker.join().map_err(disconnected)?;
        served.and(result)
    })
}

#[cfg(test)]
pub(super) fn with<T>(
    primary: Arc<CudaContext>,
    f: impl FnOnce(&mut Link) -> Result<T>,
) -> Result<T> {
    let (server, mut link) = pair();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let ctx = CudaContext::new_non_primary(primary.ordinal(), 0)?;
            assert_ne!(primary.cu_ctx(), ctx.cu_ctx());
            server.serve(ctx, None)
        });
        let result = f(&mut link);
        drop(link);
        worker.join().map_err(disconnected)??;
        result
    })
}

pub(super) fn seed(n: usize) -> Vec<u16> {
    let mut x = 924;
    (0..n)
        .map(|_| {
            let word = next(&mut x);
            (0x3d00 | (word & 0x81ff)) as u16
        })
        .collect()
}

impl Link {
    pub(super) fn ready(&mut self) -> Result<()> {
        // The primary sends the buffer when it is ready. Acknowledge it
        // only after the peer has loaded the front and filled its caches.
        self.host = Some(
            receive(
                &self.back,
                self.deadline.saturating_duration_since(Instant::now()),
                LOAD,
            )
            .ok_or_else(|| disconnected(()))?,
        );
        self.loaded.send(()).map_err(disconnected)
    }

    fn exchange(&mut self, request: Request) -> Result<()> {
        self.send
            .send((request, self.host.take().unwrap()))
            .map_err(disconnected)?;
        self.host = Some(wait(&self.back).ok_or_else(|| disconnected(()))?);
        Ok(())
    }

    pub(super) fn reset(&mut self, past: usize, n: usize) -> Result<()> {
        self.exchange(Request::Reset(past, n))
    }

    pub(super) fn hidden(&mut self, stream: &CudaStream, to: &CudaSlice<u16>) -> Result<()> {
        self.hidden_at(stream, to, 0)
    }

    pub(super) fn hidden_at(
        &mut self,
        stream: &CudaStream,
        to: &CudaSlice<u16>,
        offset: usize,
    ) -> Result<()> {
        let bytes = to.len() * 2;
        self.exchange(Request::Hidden(offset * 2, bytes))?;
        memcpy_htod_async(
            to.device_ptr(stream).0,
            self.host.as_ref().unwrap().as_ptr(),
            bytes,
            stream,
        )?;
        stream.synchronize()?;
        #[cfg(test)]
        {
            self.bytes[0] += bytes;
        }
        Ok(())
    }

    pub(super) fn tokens(
        &mut self,
        stream: &CudaStream,
        from: &CudaSlice<u32>,
        verify: Option<(usize, &[u32])>,
    ) -> Result<()> {
        let bytes = from.len() * 4;
        memcpy_dtoh_async(
            self.host.as_mut().unwrap().as_mut_ptr(),
            from.device_ptr(stream).0,
            bytes,
            stream,
        )?;
        stream.synchronize()?;
        let request = match verify {
            Some((past, first)) => Request::Verify(past, first.to_vec(), from.len()),
            None => Request::Tokens(from.len()),
        };
        self.exchange(request)?;
        #[cfg(test)]
        {
            self.bytes[1] += bytes;
        }
        Ok(())
    }
}
