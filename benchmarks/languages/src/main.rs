//! See README.md.

mod abi;
mod bench;
mod calls;
mod check;
mod counters;
mod engine;
mod inputs;
mod lanes;
mod loops;
mod versions;
mod wide;

use std::process::ExitCode;

use symplect3d::scenes::SnowShoreMacroScene;

const USAGE: &str = "usage: symplect3d-languages check | bench [ROUNDS] [FILE] | calls [ROUNDS]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rounds = args.get(1).map_or(Ok(15), |rounds| rounds.parse());
    let (Some(command), Ok(rounds @ 1..)) = (args.first(), rounds) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let scene = SnowShoreMacroScene::new();
    println!("{}\n", env!("COMPILER"));
    match (command.as_str(), args.len()) {
        ("check", 1) => {
            if !check::check(&scene) {
                eprintln!("a version that should have the bits of the engine differs");
                return ExitCode::FAILURE;
            }
        }
        ("bench", ..=3) => bench::bench(&scene, rounds, args.get(2).map(String::as_str)),
        ("calls", ..=2) => calls::calls(&scene, rounds),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}
