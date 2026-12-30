//! `Model::replay_prompts` on the made-up model, against a reference whose inputs are counted token
//! by token and whose layers the model wrote itself.
use super::{images::rows_of, *};
use crate::replay_images::{
    Mistake, ReplayOptions,
    testing::{Folder, Prompt, Saved, write_run},
};

type Token = (&'static str, &'static str, i64, bool);

fn missed(held: Result<()>, what: &str) {
    match held {
        Err(RuntimeError::Verification(e)) if e.contains(what) => {
            println!("missed as it should: {e}")
        }
        other => panic!("{other:?} instead of a miss of {what}"),
    }
}

/// Writes a reference of what `model` itself gives after `prompts`, and returns its tokens.
fn write_reference(
    model: &mut Model<'_>,
    reference: &Path,
    options: &ReplayOptions<'_>,
    prompts: &[Prompt],
    vector: impl Fn(usize) -> Vec<u16>,
) -> Result<Vec<Token>> {
    std::fs::create_dir_all(reference)?;
    write_run(reference, 40, prompts, &[])?;
    let run: crate::replay::RunReport =
        serde_json::from_slice(&std::fs::read(reference.join("run.json"))?)?;
    let mut tokens = Vec::new();
    for (prompt, read) in prompts.iter().zip(&run.run.prompts) {
        let mut session = model.session(prompt.ids.len() + 1)?;
        session.set_images(options.images(read)?)?;
        let mut ids = prompt.ids.clone();
        for step in ["prefill", "decode"] {
            let dir = reference.join(prompt.name).join(step);
            let row = |id: i64| rows_of(model, &[id as u32]).expect("a row of the embedding");
            let past = session.len();
            let inputs = dir.join("inputs.safetensors");
            prompt.write_inputs(&inputs, (past, &ids), row, &vector)?;
            let mut layers = vec![Vec::new(); 40];
            let mut logits = Vec::new();
            for chunk in ids.chunks(PREFILL_CHUNK) {
                let mut keep = |_: usize, i: usize, x: &[u16]| -> Result<()> {
                    layers[i].extend_from_slice(x);
                    Ok(())
                };
                let one = std::slice::from_mut(&mut session);
                // The logits of all rows of a whole chunk have no room.
                let mode = match chunk.len() == PREFILL_CHUNK {
                    true => OutputMode::None,
                    false => OutputMode::Last,
                };
                logits = model.run(&[chunk.to_vec()], one, Some(&mut keep), mode)?;
            }
            for (i, x) in layers.into_iter().enumerate() {
                let mut file = Saved::default();
                file.bf16(&format!("layers.{i}.out"), &[1, x.len() / 8192, 8192], &x);
                file.write(&dir.join(format!("layer_{i:02}.safetensors")))?;
            }
            let row: Vec<f32> = logits[0].iter().map(|&x| bf16_to_f32(x)).collect();
            let top = row.iter().copied().fold(f32::MIN, f32::max);
            let token = row.iter().position(|&x| x == top).expect("a best one") as i64;
            // A model of noise is chaotic: the kernels of the service's step round otherwise than
            // those of the layers, and after 40 layers that is another token now and then, as it
            // is when the same prompt is cut elsewhere. So only the prompts are clear here.
            tokens.push((prompt.name, step, token, step == "prefill"));
            ids = vec![token];
        }
        model.close(session);
    }
    write_run(reference, 40, prompts, &tokens)?;
    Ok(tokens)
}

#[test]
#[ignore = "requires CUDA with 10 GB free, NVRTC and 3 GB of disk"]
fn gpu_the_replay_of_the_whole_model_notices_what_enters_it() -> Result<()> {
    let positions = 2 * PREFILL_CHUNK;
    Fixture::new()?.with(1, positions, positions, |model| {
        let folder = Folder::new("live")?;
        let (card, reference) = (folder.0.join("card"), folder.0.join("ref"));
        let vocab = VOCAB as i64;
        let prompts = [
            Prompt::new("image_first", vocab, 20, &[(3, [3, 2])]),
            // The end of the first chunk is inside a row of the image.
            Prompt::new("image_straddle", vocab, 2070, &[(2030, [3, 11])]),
            Prompt::new("image_two", vocab, 60, &[(1, [2, 4]), (20, [5, 3])]),
        ];
        // The vectors are embedding rows of other tokens, so of the size of those the model knows.
        let vectors = rows_of(model, &(0..64).map(|k| k * 977 + 5).collect::<Vec<_>>())?;
        let vector = |k: usize| vectors[k * 2048..][..2048].to_vec();
        for prompt in &prompts {
            prompt.write_card(&card, vector)?;
        }
        let options = ReplayOptions {
            card: Some(&card),
            ..Default::default()
        };
        let mut tokens = write_reference(model, &reference, &options, &prompts, vector)?;
        model.replay_prompts(&reference, &options)?;

        // A reference of text goes the same way, without a card.
        let text = folder.0.join("text");
        let (words, bare) = (
            [Prompt::new("text", vocab, 20, &[])],
            ReplayOptions::default(),
        );
        write_reference(model, &text, &bare, &words, vector)?;
        model.replay_prompts(&text, &bare)?;

        // Each mistake is found by the input that it changes, though the model takes it.
        let with = |mistake| ReplayOptions {
            mistake: Some(mistake),
            prompt: Some("image_two"),
            ..options.clone()
        };
        let vectors = with(Mistake::VectorsOneRowOff);
        missed(
            model.replay_prompts(&reference, &vectors),
            "image_two prefill: embeds differ from token 1 on",
        );
        // The second column of the first row is the first token that is not at its index.
        let index = with(Mistake::IndexPositions);
        missed(
            model.replay_prompts(&reference, &index),
            "image_two prefill: cos differ from token 2 on",
        );
        // The inputs of the long prompt are judged as those of the others.
        let straddle = ReplayOptions {
            mistake: Some(Mistake::VectorsOneRowOff),
            prompt: Some("image_straddle"),
            ..options.clone()
        };
        missed(
            model.replay_prompts(&reference, &straddle),
            "image_straddle prefill: embeds differ from token 2030 on",
        );

        // Another token than that of the reference is missed only where it is clear, and after the
        // long prompt it is a note.
        let of = |tokens: &[Token], name| {
            let at = tokens.iter().position(|t| t.0 == name);
            at.expect("written above")
        };
        let (long, two) = (of(&tokens, "image_straddle"), of(&tokens, "image_two"));
        tokens[long].2 += 1;
        write_run(&reference, 40, &prompts, &tokens)?;
        model.replay_prompts(&reference, &options)?;
        tokens[two].2 += 1;
        write_run(&reference, 40, &prompts, &tokens)?;
        missed(
            model.replay_prompts(&reference, &options),
            "2 of them, first image_two prefill layers: token",
        );
        tokens[two].3 = false;
        write_run(&reference, 40, &prompts, &tokens)?;
        model.replay_prompts(&reference, &options)?;
        // A clear token of the long prompt alone judges nothing.
        for token in &mut tokens {
            token.3 = token.0 == "image_straddle";
        }
        write_run(&reference, 40, &prompts, &tokens)?;
        missed(
            model.replay_prompts(&reference, &options),
            "nothing was judged",
        );
        // Without the prompt that was lost there is no verdict on the others.
        write_run(&reference, 40, &prompts[..2], &tokens)?;
        missed(
            model.replay_prompts(&reference, &options),
            "the reference has",
        );
        Ok(())
    })
}
