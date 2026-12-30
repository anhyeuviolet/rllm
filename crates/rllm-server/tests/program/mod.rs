//! The program itself, `rllm-server CHECKPOINT --fake`, with all it prints in one file.
use std::{
    fs::File,
    net::{SocketAddr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    sync::atomic::{AtomicU32, Ordering::Relaxed},
    time::{Duration, Instant},
};

/// A directory of its own, with a tokenizer as the only part of a checkpoint. Gone at the end.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "rllm-program-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Relaxed)
        );
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        crate::common::tokenizer::write_tokenizer(&dir);
        Self(dir)
    }
    pub fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A port that nobody has right now.
pub fn free() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap()
}

pub struct Program {
    child: Child,
    log: PathBuf,
    pub at: SocketAddr,
}

impl Program {
    /// `rllm-server` with exactly `args`. `at` is only where the caller will look for it.
    pub fn run(dir: &Dir, args: &[&str], env: &[(&str, &str)], at: SocketAddr) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let log = dir
            .0
            .join(format!("program-{}.log", NEXT.fetch_add(1, Relaxed)));
        let out = File::create(&log).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_rllm-server"));
        command.args(args).env_remove("NINFER_KEY");
        command.envs(env.iter().copied());
        command.stdout(out.try_clone().unwrap()).stderr(out);
        let child = command.spawn().unwrap();
        Self { child, log, at }
    }

    /// The server with a fixed answer, on a port of its own.
    pub fn fake(dir: &Dir, more: &[&str], env: &[(&str, &str)]) -> Self {
        let at = free();
        let (checkpoint, listen) = (dir.file(""), at.to_string());
        let args = [&checkpoint, "--fake", "--listen", &listen];
        Self::run(dir, &[&args[..], more].concat(), env, at)
    }

    /// None while it runs.
    pub fn ended(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().unwrap()
    }

    /// Waits for an end by itself: the exit code, and all it printed.
    pub fn end(mut self) -> (i32, String) {
        let since = Instant::now();
        while self.ended().is_none() {
            assert!(since.elapsed() < Duration::from_secs(60), "it does not end");
            std::thread::sleep(Duration::from_millis(5));
        }
        let code = self.ended().unwrap().code().unwrap();
        (code, read(&self.log))
    }

    /// Ends it by force. Returns all it printed.
    pub fn kill(mut self) -> String {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
        read(&self.log)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read(log: &Path) -> String {
    String::from_utf8_lossy(&std::fs::read(log).unwrap()).into_owned()
}
