//! What a call into another language costs.

use std::hint::black_box;

use symplect3d::scenes::SnowShoreMacroScene;
use symplect3d::{math, sdf};

use crate::abi::{Hit, Ray};
use crate::bench::{alternate, measure, quartiles};
use crate::counters::{self, MEASURES};
use crate::inputs::{Inputs, Kernel, Outputs};
use crate::versions::{self, run, FOREIGN};

#[inline(never)]
extern "C" fn nothing() {
    black_box(());
}

/// Medians of the first measure for one call of each `work(i)`.
fn medians(rounds: usize, count: usize, mut work: impl FnMut(usize)) -> Vec<f64> {
    let mut costs = vec![Vec::new(); count];
    alternate(rounds, count, |_, i| {
        costs[i].push(measure(0.02, || work(i)))
    });
    let (_, of) = MEASURES[0];
    costs
        .iter()
        .map(|costs| quartiles(costs.iter().map(of))[1])
        .collect()
}

pub fn calls(scene: &SnowShoreMacroScene, rounds: usize) {
    let inputs = Inputs::new(scene);
    let mut out = Outputs::new(&inputs);
    counters::prepare();

    let unit = MEASURES[0].0;
    println!("### An empty function, in {unit} per call\n\n| Language | |\n|---|---:|");
    const CALLS: usize = 1000;
    let functions: Vec<_> = FOREIGN
        .iter()
        .filter(|foreign| !foreign.fused && foreign.runs_here())
        .filter_map(|foreign| Some((foreign.name, foreign.nothing?)))
        .collect();
    let empty = medians(rounds, functions.len() + 2, |i| {
        for _ in 0..CALLS {
            match i {
                0 => black_box(()),
                1 => black_box(nothing as extern "C" fn())(),
                // SAFETY: The functions do nothing.
                _ => unsafe { black_box(functions[i - 2].1)() },
            }
        }
    });
    let names = ["no call", "Rust"]
        .into_iter()
        .chain(functions.iter().map(|f| f.0));
    for (name, cost) in names.zip(&empty) {
        println!("| {name} | {:.2} |", cost / CALLS as f64);
    }

    // The width of the lanes, a batch of the renderer, a row, and everything at once
    let count = inputs.count(Kernel::March);
    let batches = [8, 64, 640, count];
    println!("\n### A march in calls of different length, in {unit} per ray\n");
    println!("| Version | 8 rays | 64 rays | 640 rays | {count} rays |");
    println!("|---|---:|---:|---:|---:|");
    let versions = versions::all();
    let versions: Vec<_> = versions
        .iter()
        .filter(|version| version.exact() && version.has(Kernel::March))
        .collect();
    let costs = medians(rounds, versions.len() * batches.len(), |i| {
        let (version, batch) = (versions[i / batches.len()], batches[i % batches.len()]);
        run(&**version, Kernel::March, &inputs, batch, &mut out);
    });
    for (version, costs) in versions.iter().zip(costs.chunks(batches.len())) {
        let cells: Vec<_> = costs
            .iter()
            .map(|cost| format!("{:.0}", cost / count as f64))
            .collect();
        println!("| {} | {} |", version.name(), cells.join(" | "));
    }

    println!("\n### Rays and hits in the types of the engine, in {unit} per ray\n");
    println!("| | 64 rays |\n|---|---:|");
    let rays = &inputs.shore.engine_rays[..64];
    let (mut there, mut back) = ([Ray::default(); 64], [None::<sdf::Hit>; 64]);
    let hits: Vec<Hit> = out.hits[count / 2..][..64].to_vec();
    let costs = medians(rounds, 2, |i| {
        if i == 0 {
            let rays: &[math::Ray] = black_box(rays);
            for (to, from) in there.iter_mut().zip(rays) {
                *to = from.into();
            }
            black_box(&mut there);
        } else {
            for (to, &from) in back.iter_mut().zip(black_box(&hits)) {
                *to = from.into();
            }
            black_box(&mut back);
        }
    });
    for (name, cost) in ["rays, on the way there", "hits, on the way back"]
        .iter()
        .zip(costs)
    {
        println!("| {name} | {:.1} |", cost / 64.0);
    }
}
