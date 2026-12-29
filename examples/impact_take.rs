// SPDX-License-Identifier: MIT
// Impact Take by tuzuminami (MIT). PHY design credit — see THIRD_PARTY_NOTICES.md, PHY.
// Bake and replay inspired by Physika by voyager-so. Engine MIT OR Apache-2.0,
// Copyright (c) 2026 Nullframe, Inc. No Physika code, add-on or binaries included.
// https://github.com/voyager-so/physika/blob/8afe8689e6494778b46c5f6d72001c03178362d1/README.md
// https://github.com/voyager-so/physika/blob/8afe8689e6494778b46c5f6d72001c03178362d1/LICENSE
//! Two blocks collide in the air. The collision is computed once and every step of 1/240 s
//! gets a file with its poses and contacts. Any step is then drawn from its own file, in any
//! order. Without arguments the frames around the first contact are drawn backwards.
//!
//! The files are for drawing only. To go on with the simulation, bake again from the start.
//!
//! ```bash
//! cargo run --release --example impact_take
//! cargo run --release --example impact_take -- bake out/impact
//! cargo run --release --example impact_take -- render out/impact 60 48 56
//! ```

#[path = "support/impact.rs"]
mod impact;
#[path = "support/take.rs"]
mod take;

use std::error::Error;
use std::fs;
use std::path::Path;
use symplect3d::qa::QaReport;

fn draw(dir: &Path, tick: u32) -> Result<(), Box<dyn Error>> {
    let path = impact::path(dir, tick);
    let frame = take::Snapshot::load(&path, impact::CASE, tick)
        .map_err(|e| format!("cannot use {}: {e}", path.display()))?;
    let pair = impact::render(&frame, 640, 360, 4)?;
    let qa = QaReport::evaluate("impact_take", tick, &pair);
    if !qa.pass {
        return Err(qa.to_json().into());
    }
    pair.beauty
        .save_png(dir.join(format!("beauty_{tick:04}.png")))?;
    pair.clay
        .save_png(dir.join(format!("clay_{tick:04}.png")))?;
    qa.save_json(dir.join(format!("qa_{tick:04}.json")))?;
    println!(
        "tick {tick}, {} contacts, geometry {}",
        frame.events.len(),
        qa.geometry_hash_hex
    );
    for e in frame.events {
        println!(
            "  {:?} at {:?}, impulse {} N s",
            e.bodies, e.position, e.impulse
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dir = Path::new(args.get(1).map_or("out/impact_take", String::as_str));
    match &args[..] {
        [] => {
            let first = impact::bake(dir)?;
            println!("First contact at tick {first}");
            for tick in [
                first + impact::PAD,
                first + 1,
                first,
                first - 1,
                first - impact::PAD,
            ] {
                draw(dir, tick)?;
            }
        }
        [op, _] if op == "bake" => {
            let first = impact::bake(dir)?;
            println!(
                "First contact at tick {first}, saved ticks 0 through {}",
                first + impact::PAD
            );
            return Ok(());
        }
        [op, _, ticks @ ..] if op == "render" && !ticks.is_empty() => {
            for tick in ticks {
                draw(dir, tick.parse()?)?;
            }
        }
        _ => return Err("usage: impact_take [bake DIR | render DIR TICK ...]".into()),
    }
    let credits = include_str!("impact_take.rs")
        .lines()
        .take_while(|s| s.starts_with("// "))
        .map(|s| &s[3..])
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(dir.join("credits.txt"), credits)?;
    Ok(())
}
