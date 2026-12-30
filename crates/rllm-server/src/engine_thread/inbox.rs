//! What the engine thread does between two steps.
//!
//! Requests can come faster than the thread takes them. So it takes only some of them before the
//! next step, and the rest wait here, in order. What ends work never waits behind them.
use super::Command;
use std::{
    collections::VecDeque,
    sync::mpsc::{Receiver, RecvTimeoutError},
    time::Duration,
};

/// The most requests taken between two steps. More than the queue would hold only means more
/// refusals, and 1000 clients at once all have an answer after 32 steps, far within
/// [`crate::policy::ACCEPT`].
const REQUESTS: usize = 32;
/// The most commands looked at between two steps. A cancel for a request that has ended costs
/// next to nothing, but there is one for every request that ever was.
const LOOKED_AT: usize = 1024;

pub(super) struct Inbox<'a> {
    channel: &'a Receiver<Command>,
    /// Requests that came and were not taken yet.
    waiting: VecDeque<Command>,
    /// A cancel whose request had to be taken first.
    then: Option<Command>,
    /// Since the last step.
    requests: usize,
    looked_at: usize,
}

impl<'a> Inbox<'a> {
    pub fn new(channel: &'a Receiver<Command>) -> Self {
        Self {
            channel,
            waiting: VecDeque::new(),
            then: None,
            requests: 0,
            looked_at: 0,
        }
    }

    /// The next command to carry out before the next step. None: the step is due.
    pub fn next(&mut self) -> Option<Command> {
        if self.then.is_some() {
            return self.then.take();
        }
        while self.looked_at < LOOKED_AT {
            let Ok(command) = self.channel.try_recv() else {
                break;
            };
            self.looked_at += 1;
            match command {
                Command::Submit { .. } => self.waiting.push_back(command),
                Command::Cancel(gone) => {
                    // Its request still waits here: take it, so that it is counted and logged as
                    // any other, and end it at once.
                    let asked = |c: &Command| matches!(c, Command::Submit { ticket, .. } if *ticket == gone);
                    let Some(at) = self.waiting.iter().position(asked) else {
                        return Some(command);
                    };
                    self.then = Some(command);
                    return self.waiting.remove(at);
                }
                // A request that already holds its place in the queue.
                Command::Encoded { .. } => return Some(command),
                Command::Shutdown => return Some(command),
            }
        }
        if self.requests == REQUESTS {
            return None;
        }
        self.requests += 1;
        self.waiting.pop_front()
    }

    /// A step was made: the counts start again.
    pub fn stepped(&mut self) {
        (self.requests, self.looked_at) = (0, 0);
    }

    /// The next command while there is nothing to step, so without a limit.
    pub fn wait(&mut self, time: Option<Duration>) -> Result<Command, RecvTimeoutError> {
        self.stepped();
        match (self.next(), time) {
            (Some(command), _) => Ok(command),
            (None, Some(time)) => self.channel.recv_timeout(time),
            (None, None) => self
                .channel
                .recv()
                .map_err(|_| RecvTimeoutError::Disconnected),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn submit(ticket: u64) -> Command {
        use crate::request::{Prompt, Request, Timing};
        let request = Request {
            prompt: Prompt {
                tokens: vec![1],
                shared: None,
                thinking: false,
                flags: Default::default(),
                timing: Timing::default(),
                images: Vec::new(),
                holds: Vec::new(),
                place: None,
            },
            max_tokens: 1,
            sampling: Default::default(),
            seed: 0,
            stop: Vec::new(),
            ignore_eos: false,
            min_tokens: 0,
            form: None,
            one_call: false,
            extras: Default::default(),
            penalties: None,
        };
        Command::Submit {
            ticket,
            request: Box::new(request),
            to: tokio::sync::mpsc::unbounded_channel().0,
            reply: tokio::sync::oneshot::channel().0,
            back: mpsc::channel().0,
        }
    }

    /// What comes before the next step: a request as its ticket, a cancel as minus its ticket.
    fn until_the_step(inbox: &mut Inbox) -> Vec<i64> {
        std::iter::from_fn(|| inbox.next())
            .map(|command| match command {
                Command::Submit { ticket, .. } => ticket as i64,
                Command::Cancel(ticket) => -(ticket as i64),
                Command::Shutdown => 0,
                Command::Encoded { .. } => unreachable!("no test sends one"),
            })
            .collect()
    }

    #[test]
    fn requests_wait_for_the_next_step_and_nothing_else_does() {
        let (to, channel) = mpsc::channel();
        let mut inbox = Inbox::new(&channel);
        let some = REQUESTS as i64;
        let send = |command| to.send(command).unwrap();
        (1..=2 * REQUESTS as u64 + 5).for_each(|ticket| send(submit(ticket)));
        // The first of all, the last of all, and one that nobody knows.
        send(Command::Cancel(1));
        send(Command::Cancel(2 * REQUESTS as u64 + 5));
        send(Command::Cancel(9999));
        let last = 2 * some + 5;
        let mut first = vec![1, -1, last, -last, -9999];
        first.extend(2..some + 2);
        assert_eq!(until_the_step(&mut inbox), first);
        // Nothing more before the step, but for what ends work.
        assert!(inbox.next().is_none());
        send(Command::Cancel(7));
        send(Command::Shutdown);
        assert_eq!(until_the_step(&mut inbox), [-7, 0]);
        inbox.stepped();
        let second: Vec<_> = (some + 2..2 * some + 2).collect();
        assert_eq!(until_the_step(&mut inbox), second);
        inbox.stepped();
        assert_eq!(
            until_the_step(&mut inbox),
            [2 * some + 2, 2 * some + 3, 2 * some + 4]
        );
        // Without a step there is no limit, and what waits comes first.
        (1..=3).for_each(|ticket| send(submit(ticket)));
        inbox.requests = REQUESTS;
        let next = inbox.wait(Some(Duration::ZERO));
        assert!(matches!(next, Ok(Command::Submit { ticket: 1, .. })));
        assert_eq!(until_the_step(&mut inbox), [2, 3]);
        let none = inbox.wait(Some(Duration::ZERO));
        assert!(matches!(none, Err(RecvTimeoutError::Timeout)));
        drop(to);
        let none = inbox.wait(None);
        assert!(matches!(none, Err(RecvTimeoutError::Disconnected)));
    }

    #[test]
    fn cancels_without_end_do_not_hold_a_step_back() {
        let (to, channel) = mpsc::channel();
        let mut inbox = Inbox::new(&channel);
        for _ in 0..3 * LOOKED_AT {
            to.send(Command::Cancel(5)).unwrap();
        }
        assert_eq!(until_the_step(&mut inbox).len(), LOOKED_AT);
        inbox.stepped();
        assert_eq!(until_the_step(&mut inbox).len(), LOOKED_AT);
    }
}
