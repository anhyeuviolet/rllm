//! The flags of images and where the encoder goes, decided at start-up before anything loads.
//!
//! - A second card, the one of the front: the encoder goes there, beside the band, and is paid for
//!   out of `--front-reserve-mib`. A reserve too small for it is refused at start. While the front
//!   is down the encoder is unloaded, so that the band can come back, and images get a 503; text
//!   goes on.
//! - `--vision-on-main`: on the main card instead, before the model, so that the KV pages are
//!   what is left: fewer sessions or a shorter context fit. Nothing is lowered without a word: a
//!   `--kv-pages` or a `--min-capacity` that no longer fits refuses to start.
//! - One card without `--vision-on-main`, or `--no-vision`: no encoder is loaded, and images get
//!   the 400 of a server without images.
use super::{
    Limits,
    card::{Cost, Place},
};
use std::{path::Path, time::Duration};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Flags {
    /// `--no-vision`.
    pub off: bool,
    /// `--vision-on-main`.
    pub on_main: bool,
    pub limits: Limits,
}

pub const USAGE: &str = "Images:
  --no-vision          load no image encoder and refuse images with a 400, as before them
  --vision-on-main     the image encoder on the main card, for a server without a second card:
                       it takes about 1.6 GiB there, so the KV pages hold fewer tokens
  --image-ram-mib N    host memory for the files, patches and vectors of waiting and running
                       image requests, default 4096; past it a request gets a 429
  --image-decoders N   images decoded at once, default 2
  --image-decode-mib N host memory that images being decoded may take at once, default 5120
  --image-timeout-s N  longest the encoder may take on one image before every request that
                       waits for it fails and it is loaded again, and longest a request waits
                       while the encoder gives nothing, default 60";

impl Flags {
    /// Takes a flag of images. None for a flag that is not one; Some(None) for a wrong value.
    pub fn take(
        &mut self,
        flag: &str,
        value: &mut impl FnMut() -> Option<String>,
    ) -> Option<Option<()>> {
        let positive = |text: Option<String>| text?.parse::<u64>().ok().filter(|&n| n > 0);
        let mib = |n: u64| n.checked_mul(1 << 20);
        let l = &mut self.limits;
        let taken = match flag {
            "--no-vision" => {
                self.off = true;
                Some(())
            }
            "--vision-on-main" => {
                self.on_main = true;
                Some(())
            }
            "--image-ram-mib" => positive(value()).and_then(mib).map(|n| l.held_bytes = n),
            "--image-decode-mib" => positive(value()).and_then(mib).map(|n| l.decode_bytes = n),
            "--image-decoders" => positive(value())
                .filter(|&n| n <= 64)
                .map(|n| l.decoders = n as usize),
            "--image-timeout-s" => positive(value()).map(|n| l.timeout = Duration::from_secs(n)),
            _ => return None,
        };
        Some(taken)
    }

    pub fn check(&self) -> Result<(), String> {
        if self.off && self.on_main {
            return Err("--no-vision and --vision-on-main ask for opposite things".into());
        }
        // The largest file Pillow opens must be able to decode alone.
        let largest = rllm_image::peak_bytes(&rllm_image::ImageInfo {
            format: rllm_image::Format::Png,
            width: 13_377,
            height: 13_377,
            tokens: 16_384,
        });
        if self.limits.decode_bytes < largest {
            return Err(format!(
                "--image-decode-mib {}: the largest image that is taken may need {} MiB to decode",
                self.limits.decode_bytes >> 20,
                largest.div_ceil(1 << 20)
            ));
        }
        Ok(())
    }
}

/// Where the encoder goes, as start-up decided.
#[derive(Debug, Clone, PartialEq)]
pub enum Plan {
    /// No encoder: images get the 400 of a server without images, and why.
    Refused(String),
    /// On the second card, beside the band.
    Second { place: Place, cost: Cost },
    /// On the main card, before the model.
    Main { place: Place, cost: Cost },
}

/// Decides where the encoder goes. `second`: the ordinal of the second card, if the server has
/// one; `main`: that of the main card. Refuses a second card whose reserve the encoder does not
/// fit, before anything loads.
pub fn plan(
    flags: &Flags,
    checkpoint: &Path,
    main: usize,
    second: Option<usize>,
    reserve_mib: u64,
) -> Result<Plan, String> {
    if flags.off {
        return Ok(Plan::Refused("--no-vision".into()));
    }
    if second.is_none() && !flags.on_main {
        return Ok(Plan::Refused(
            "no second card for the image encoder; --vision-on-main puts it on the main card"
                .into(),
        ));
    }
    let config = checkpoint.join("config.json");
    let cost = match Cost::of(&config) {
        Ok(cost) => cost,
        // Asked for by name: not a server that quietly reads no images.
        Err(why) if flags.on_main => {
            return Err(format!(
                "--vision-on-main: the checkpoint has no image encoder ({why})"
            ));
        }
        Err(why) => {
            return Ok(Plan::Refused(format!(
                "the checkpoint has no image encoder ({why})"
            )));
        }
    };
    let place = |ordinal| Place {
        weights: checkpoint.to_path_buf(),
        config: config.clone(),
        ordinal,
    };
    match second {
        Some(ordinal) if !flags.on_main => {
            let need = cost.total().div_ceil(1 << 20);
            if need > reserve_mib {
                return Err(format!(
                    "the image encoder needs {need} MiB of the second card ({} MiB of weights, \
                     {} MiB of work), more than the {reserve_mib} MiB of --front-reserve-mib. \
                     Raise --front-reserve-mib, or start with --vision-on-main or --no-vision",
                    cost.weights.div_ceil(1 << 20),
                    cost.work.div_ceil(1 << 20)
                ));
            }
            Ok(Plan::Second {
                place: place(ordinal),
                cost,
            })
        }
        _ => Ok(Plan::Main {
            place: place(main),
            cost,
        }),
    }
}

impl Plan {
    /// The line of start-up.
    pub fn line(&self, reserve_mib: u64) -> String {
        let mib = |b: u64| b.div_ceil(1 << 20);
        match self {
            Plan::Refused(why) => format!("images: refused ({why})"),
            Plan::Second { place, cost } => format!(
                "images: read by an encoder on the second card (card {}) while its front is up: \
                 it takes {} MiB ({} MiB of weights, {} MiB of work), {} MiB of the {} MiB of \
                 --front-reserve-mib are left",
                place.ordinal,
                mib(cost.total()),
                mib(cost.weights),
                mib(cost.work),
                reserve_mib.saturating_sub(mib(cost.total())),
                reserve_mib
            ),
            Plan::Main { place, cost } => format!(
                "images: read by an encoder on the main card (card {}, --vision-on-main): it \
                 takes {} MiB ({} MiB of weights, {} MiB of work) before the model, and the KV \
                 pages are what is left",
                place.ordinal,
                mib(cost.total()),
                mib(cost.weights),
                mib(cost.work)
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(line: &str) -> Option<Flags> {
        let mut flags = Flags::default();
        let mut words = line.split_whitespace().map(String::from);
        while let Some(flag) = words.next() {
            flags.take(&flag, &mut || words.next())??;
        }
        Some(flags)
    }

    #[test]
    fn the_flags_of_images_and_their_defaults() {
        let d = flags("").unwrap();
        assert_eq!(d, Flags::default());
        assert_eq!(
            (
                d.limits.held_bytes,
                d.limits.decode_bytes,
                d.limits.decoders
            ),
            (4096 << 20, 5120 << 20, 2)
        );
        assert_eq!(d.limits.timeout, Duration::from_secs(60));
        let f = flags(
            "--image-ram-mib 100 --image-decoders 3 --image-decode-mib 6000 --image-timeout-s 9",
        )
        .unwrap();
        assert_eq!(
            (
                f.limits.held_bytes,
                f.limits.decoders,
                f.limits.decode_bytes
            ),
            (100 << 20, 3, 6000 << 20)
        );
        assert_eq!(f.limits.timeout, Duration::from_secs(9));
        assert!(f.check().is_ok());
        for wrong in [
            "--image-ram-mib 0",
            "--image-decoders x",
            "--image-timeout-s",
        ] {
            assert!(flags(wrong).is_none(), "{wrong}");
        }
        assert!(flags("--image-decode-mib 100").unwrap().check().is_err());
        assert!(
            flags("--no-vision --vision-on-main")
                .unwrap()
                .check()
                .is_err()
        );
        assert!(Flags::default().take("--other", &mut || None).is_none());
    }

    /// A checkpoint whose config.json has the `vision_config` of the service.
    fn checkpoint() -> tempdir::Dir {
        let dir = tempdir::Dir::new();
        let config = r#"{"vision_config": {"depth": 27, "hidden_size": 1152,
            "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 4304, "num_heads": 16,
            "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3,
            "deepstack_visual_indexes": []}}"#;
        std::fs::write(dir.0.join("config.json"), config).unwrap();
        dir
    }

    mod tempdir {
        pub struct Dir(pub std::path::PathBuf);
        impl Dir {
            pub fn new() -> Self {
                let name = format!("rllm-vision-setup-{}", crate::random());
                let path = std::env::temp_dir().join(name);
                std::fs::create_dir_all(&path).unwrap();
                Self(path)
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn where_the_encoder_goes_and_what_it_takes() {
        let dir = checkpoint();
        let path = &dir.0;
        let none = Flags::default();
        let refused = |plan: Result<Plan, String>| match plan.unwrap() {
            Plan::Refused(why) => why,
            other => panic!("{other:?}"),
        };
        // One card: no encoder, unless asked for.
        assert!(refused(plan(&none, path, 0, None, 2700)).contains("--vision-on-main"));
        let off = Flags {
            off: true,
            ..Flags::default()
        };
        assert_eq!(refused(plan(&off, path, 0, Some(1), 2700)), "--no-vision");
        // The second card pays for it out of its reserve.
        let Plan::Second { place, cost } = plan(&none, path, 0, Some(1), 2700).unwrap() else {
            panic!()
        };
        assert_eq!(place.ordinal, 1);
        // As measured: about 852 MiB of weights, and about 700 of work with cuBLASLt.
        let mib = |b: u64| b >> 20;
        assert!((840..=860).contains(&mib(cost.weights)), "{cost:?}");
        assert!((650..=900).contains(&mib(cost.work)), "{cost:?}");
        let line = Plan::Second { place, cost }.line(2700);
        println!("{line}");
        assert!(
            line.contains("of the 2700 MiB of --front-reserve-mib are left"),
            "{line}"
        );
        let small = plan(&none, path, 0, Some(1), 1000).unwrap_err();
        println!("{small}");
        println!(
            "{}",
            Plan::Refused(refused(plan(&none, path, 0, None, 2700))).line(2700)
        );
        assert!(
            small.contains("more than the 1000 MiB of --front-reserve-mib"),
            "{small}"
        );
        // The operator's switch puts it on the main card, with or without a second one.
        let main = Flags {
            on_main: true,
            ..Flags::default()
        };
        for second in [None, Some(1)] {
            let planned = plan(&main, path, 0, second, 1000).unwrap();
            assert!(matches!(&planned, Plan::Main { place, .. } if place.ordinal == 0));
            println!("{}", planned.line(1000));
        }
        // A checkpoint without an encoder reads no images.
        let empty = tempdir::Dir::new();
        assert!(refused(plan(&none, &empty.0, 0, Some(1), 2700)).contains("no image encoder"));
        // Unless it was asked for by name: then the server does not start.
        let why = plan(&main, &empty.0, 0, None, 2700).unwrap_err();
        assert!(why.starts_with("--vision-on-main: the checkpoint has no image encoder"));
    }
}
