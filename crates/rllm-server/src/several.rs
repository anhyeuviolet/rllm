//! The answers of one request with `n` above 1, each of them a request to the engine, read as
//! they come.
use std::{
    pin::Pin,
    task::{Context, Poll},
};

/// Something that gives one item after the other.
pub trait Source: Sized + Send + 'static {
    type Item: Send + 'static;
    fn pull(&mut self) -> impl Future<Output = Self::Item> + Send;
}

type Pulled<S> = (S, <S as Source>::Item);
type Pulling<S> = Pin<Box<dyn Future<Output = Pulled<S>> + Send>>;

pub struct Several<S: Source> {
    /// Each source waits for its next item. None: it is with the caller, or done with.
    all: Vec<Option<Pulling<S>>>,
    /// Where to look first, so that none is always behind the others.
    first: usize,
}

impl<S: Source> Several<S> {
    pub fn new(sources: Vec<S>) -> Self {
        let mut out = Self {
            all: sources.iter().map(|_| None).collect(),
            first: 0,
        };
        for (i, source) in sources.into_iter().enumerate() {
            out.put(i, source);
        }
        out
    }

    /// Waits for the next item of `source`, number `i`.
    pub fn put(&mut self, i: usize, mut source: S) {
        self.all[i] = Some(Box::pin(async move {
            let item = source.pull().await;
            (source, item)
        }));
    }

    /// The next item of any source, which stays with the caller until it is [`put`](Self::put)
    /// back. None once no source is left.
    pub async fn next(&mut self) -> Option<(usize, S, S::Item)> {
        std::future::poll_fn(|context| self.poll(context)).await
    }

    fn poll(&mut self, context: &mut Context<'_>) -> Poll<Option<(usize, S, S::Item)>> {
        let count = self.all.len();
        let mut waits = false;
        for i in (0..count).map(|i| (self.first + i) % count) {
            let Some(pulled) = &mut self.all[i] else {
                continue;
            };
            waits = true;
            if let Poll::Ready((source, item)) = pulled.as_mut().poll(context) {
                self.all[i] = None;
                self.first = i + 1;
                return Poll::Ready(Some((i, source, item)));
            }
        }
        match waits {
            true => Poll::Pending,
            false => Poll::Ready(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    struct Numbers(UnboundedReceiver<u32>);
    impl Source for Numbers {
        type Item = Option<u32>;
        async fn pull(&mut self) -> Option<u32> {
            self.0.recv().await
        }
    }

    #[tokio::test]
    async fn every_item_comes_once_in_the_order_of_its_source() {
        let (senders, sources): (Vec<_>, Vec<_>) = (0..3)
            .map(|_| {
                let (to, from) = unbounded_channel();
                (to, Numbers(from))
            })
            .unzip();
        // All there at once, then one by one while the reader waits.
        senders
            .iter()
            .for_each(|to| (0..5).for_each(|n| to.send(n).unwrap()));
        let later = tokio::spawn(async move {
            for n in 5..20 {
                tokio::time::sleep(Duration::from_millis(1)).await;
                senders[n as usize % 3].send(n).unwrap();
            }
        });
        let mut several = Several::new(sources);
        let mut got = vec![Vec::new(); 3];
        let mut order = Vec::new();
        while let Some((i, source, item)) = several.next().await {
            if let Some(item) = item {
                got[i].push(item);
                order.push(i);
                several.put(i, source);
            }
        }
        later.await.unwrap();
        for (i, got) in got.iter().enumerate() {
            let later = (5..20).filter(|n| n % 3 == i as u32);
            assert_eq!(*got, (0..5).chain(later).collect::<Vec<_>>());
        }
        // In turn while all of them have some.
        assert_eq!(order[..15], [0, 1, 2].repeat(5));
    }

    #[tokio::test]
    async fn with_no_source_there_is_no_item() {
        assert!(Several::<Numbers>::new(Vec::new()).next().await.is_none());
    }
}
