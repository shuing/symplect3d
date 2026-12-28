//! Times every version in one thread.

use std::fmt::Write;
use std::fs;

use symplect3d::scenes::SnowShoreMacroScene;

use crate::counters::{self, Counters, Measure, MEASURES};
use crate::inputs::{Inputs, Kernel, Outputs};
use crate::versions::{self, run, Engine, Version};

/// Processor time of one measurement in s
const LEAST: f64 = 0.02;

/// Repeats `work` for `seconds` or longer. Returns the cost of one repetition.
pub fn measure(seconds: f64, mut work: impl FnMut()) -> Counters {
    let mut repeats = 1;
    loop {
        let before = counters::read();
        (0..repeats).for_each(|_| work());
        let spent = counters::read() - before;
        if spent.seconds >= seconds {
            return spent / repeats as f64;
        }
        let missing = seconds / spent.seconds.max(seconds / 100.0);
        repeats = (repeats as f64 * missing * 1.1).ceil() as usize;
    }
}

/// Calls `visit` with every round and index. The order turns by one from round to round and is
/// reversed in every other one, so that a drifting load affects all alike.
pub fn alternate(rounds: usize, count: usize, mut visit: impl FnMut(usize, usize)) {
    for round in 0..rounds {
        for i in 0..count {
            let i = if round % 2 == 0 { i } else { count - 1 - i };
            visit(round, (i + round) % count);
        }
    }
}

/// Quartiles of the numbers that are finite.
pub fn quartiles(values: impl Iterator<Item = f64>) -> [f64; 3] {
    let mut values: Vec<f64> = values.filter(|value| value.is_finite()).collect();
    if values.is_empty() {
        return [f64::NAN; 3];
    }
    values.sort_by(f64::total_cmp);
    [0.25, 0.5, 0.75].map(|share| {
        let at = share * (values.len() - 1) as f64;
        let (low, high) = (values[at.floor() as usize], values[at.ceil() as usize]);
        low + (high - low) * at.fract()
    })
}

fn digits(v: f64) -> String {
    let places = if v < 100.0 { 2 } else { 0 };
    format!("{v:.places$}")
}

pub fn bench(scene: &SnowShoreMacroScene, rounds: usize, file: Option<&str>) {
    let inputs = Inputs::new(scene);
    let mut out = Outputs::new(&inputs);
    let mut versions = versions::all();
    // The same code twice shows how much two equal versions differ.
    versions.insert(1, Box::new(Engine("Engine again")));
    counters::prepare();

    let mut json = String::new();
    let names = MEASURES.map(|(name, _)| name);
    println!(
        "{rounds} rounds. Medians per item. The last column compares the {},",
        names[0]
    );
    println!("± half the distance between the quartiles.");
    for kernel in Kernel::ALL {
        let versions: Vec<&dyn Version> = versions
            .iter()
            .map(|version| &**version)
            .filter(|version| version.has(kernel))
            .collect();
        let count = inputs.count(kernel) as f64;
        let mut costs = vec![Vec::new(); versions.len()];
        alternate(rounds, versions.len(), |_, i| {
            let work = || run(versions[i], kernel, &inputs, kernel.batch(), &mut out);
            costs[i].push(measure(LEAST, work) / count);
        });

        println!("\n### {}, {count} items\n", kernel.name());
        println!("| Version | {} | vs. engine |", names.join(" | "));
        println!("|---|{}", "---:|".repeat(names.len() + 1));
        let summary = |costs: &[Counters], (_, of): Measure| quartiles(costs.iter().map(of));
        let engine = summary(&costs[0], MEASURES[0])[1];
        for (version, costs) in versions.iter().zip(&costs) {
            let medians = MEASURES.map(|measure| digits(summary(costs, measure)[1]));
            let [low, middle, high] = summary(costs, MEASURES[0]).map(|v| 100.0 * v / engine);
            println!(
                "| {} | {} | {:+.1}% ± {:.1}% |",
                version.name(),
                medians.join(" | "),
                middle - 100.0,
                (high - low) / 2.0,
            );
            for cost in costs {
                write!(json, r#"{{"kernel": "{}""#, kernel.name()).unwrap();
                write!(json, r#", "version": "{}""#, version.name()).unwrap();
                for (name, of) in MEASURES {
                    // Unknown if the thread never ran on a performance core
                    if of(cost).is_finite() {
                        write!(json, r#", "{name}": {}"#, of(cost)).unwrap();
                    }
                }
                json.push_str("}\n");
            }
        }
    }
    if let Some(file) = file {
        fs::write(file, json).expect("the file for the measurements is not writable");
    }
}
