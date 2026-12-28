//! Compiles the C++ and ISPC kernels with the compilers of this machine and lists them in
//! `foreign.rs`. A missing compiler only shortens the list.

use std::env;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNELS: [&str; 4] = [
    "nothing()",
    "noise_near(x: *const f32, y: *const f32, out: *mut f32, count: i32)",
    "noise_far(x: *const f32, y: *const f32, out: *mut f32, count: i32)",
    "particles(air: *const Air, step: *const Step, p: *const *const f32, v: *const *const f32, \
     next: *const *mut f32, count: i32) -> i32",
];
/// The kernels that `cpp/loops.cpp` lacks
const BRANCHING: [&str; 2] = [
    "march(waves: *const Waves, rays: *const Ray, hits: *mut Hit, count: i32)",
    "density(cloud: *const Cloud, p: *const *const f32, out: *mut f32, count: i32)",
];

/// One object file: a source compiled with one set of options.
struct Version {
    name: String,
    /// CPU features to test for before a call
    features: &'static str,
    /// Whether a product and a sum may be rounded together
    fused: bool,
    branching: bool,
}

struct Objects {
    out: PathBuf,
    declarations: String,
    table: String,
    count: usize,
}

impl Objects {
    /// Runs `command` with the options for the symbol prefix and the object file.
    fn add(&mut self, mut command: Command, version: Version) {
        let prefix = format!("foreign{}", self.count);
        let object = self.out.join(format!("{prefix}.o"));
        command
            .arg(format!("-DPREFIX={prefix}"))
            .arg("-o")
            .arg(&object);
        match command.output() {
            Ok(output) if output.status.success() => {}
            Ok(output) => {
                let errors = String::from_utf8_lossy(&output.stderr);
                let first = errors
                    .lines()
                    .find(|line| line.contains("rror"))
                    .unwrap_or("");
                println!("cargo:warning=skipped {}: {first}", version.name);
                return;
            }
            Err(error) => {
                println!("cargo:warning=skipped {}: {error}", version.name);
                return;
            }
        }
        println!("cargo:rustc-link-arg={}", object.display());
        self.count += 1;

        let Version {
            name,
            features,
            fused,
            branching,
        } = version;
        let (code, table) = (&mut self.declarations, &mut self.table);
        write!(
            table,
            "Foreign {{ name: {name:?}, features: {features:?}, fused: {fused}"
        )
        .unwrap();
        for (declaration, exists) in KERNELS
            .map(|kernel| (kernel, true))
            .into_iter()
            .chain(BRANCHING.map(|kernel| (kernel, branching)))
        {
            let kernel = declaration.split('(').next().unwrap();
            if exists {
                writeln!(code, "fn {prefix}_{declaration};").unwrap();
                write!(table, ", {kernel}: Some({prefix}_{kernel})").unwrap();
            } else {
                write!(table, ", {kernel}: None").unwrap();
            }
        }
        table.push_str(" },\n");
    }
}

/// The name and version that a compiler reports, such as "Apple clang 21.0.0".
fn describe(compiler: &Path) -> Option<String> {
    let output = Command::new(compiler).arg("--version").output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    let (name, rest) = text.lines().next()?.split_once(" version ")?;
    Some(format!("{name} {}", rest.split_whitespace().next()?))
}

fn main() {
    for name in ["build.rs", "cpp", "ispc"] {
        println!("cargo:rerun-if-changed={name}");
    }
    for name in ["LANGUAGES_CXX", "ISPC", "PATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let var = |name| env::var(name).unwrap_or_default();
    let mut objects = Objects {
        out: var("OUT_DIR").into(),
        declarations: String::new(),
        table: String::new(),
        count: 0,
    };
    let rustc = Command::new(var("RUSTC"))
        .arg("--version")
        .output()
        .unwrap();
    let rustc = String::from_utf8_lossy(&rustc.stdout);
    println!(
        "cargo:rustc-env=COMPILER={} for {}",
        rustc.trim(),
        var("TARGET")
    );
    let x86 = var("CARGO_CFG_TARGET_ARCH") == "x86_64";
    if var("HOST") == var("TARGET") {
        clang(&mut objects, x86);
        ispc(&mut objects, x86);
    }
    let Objects {
        out,
        declarations,
        table,
        ..
    } = objects;
    let code = format!(
        "extern \"C\" {{\n{declarations}}}\npub const FOREIGN: &[Foreign] = &[\n{table}];\n"
    );
    std::fs::write(out.join("foreign.rs"), code).unwrap();
}

fn clang(objects: &mut Objects, x86: bool) {
    let compilers: Vec<PathBuf> = match env::var_os("LANGUAGES_CXX") {
        Some(list) => env::split_paths(&list).collect(),
        None => [
            "clang++",
            "/opt/homebrew/opt/llvm/bin/clang++",
            "/usr/bin/clang++",
        ]
        .map(PathBuf::from)
        .to_vec(),
    };
    let mut seen = Vec::new();
    for compiler in compilers {
        let Some(name) = describe(&compiler).filter(|name| name.contains("clang")) else {
            continue;
        };
        if seen.contains(&name) {
            continue;
        }
        let cpus: &[(&str, &[&str])] = if x86 {
            &[
                ("", &[]),
                ("avx2", &["-mavx2"]),
                ("avx2,fma", &["-mavx2", "-mfma"]),
            ]
        } else {
            &[("", &[])]
        };
        for &(features, options) in cpus {
            for (style, source, vector, lanes) in [
                ("loops", "cpp/loops.cpp", 0, 1),
                ("arrays x8", "cpp/lanes.cpp", 0, 8),
                ("vectors x4", "cpp/lanes.cpp", 1, 4),
                ("vectors x8", "cpp/lanes.cpp", 1, 8),
            ] {
                for fused in [false, true] {
                    // Fusing serves as a reference in one style only.
                    let fma = !x86 || features.contains("fma");
                    if (fused && (style != "vectors x8" || !fma))
                        || (!fused && features.contains("fma"))
                    {
                        continue;
                    }
                    let mut command = Command::new(&compiler);
                    command.args(["-std=c++17", "-O3", "-Wall", "-Wextra", "-c", source]);
                    command.args(["-fno-exceptions", "-fno-strict-float-cast-overflow"]);
                    command.arg(format!(
                        "-ffp-contract={}",
                        if fused { "fast" } else { "off" }
                    ));
                    command.args([format!("-DVECTOR={vector}"), format!("-DLANES={lanes}")]);
                    command.args(options);
                    let cpu = if features.is_empty() { "" } else { ", AVX2" };
                    let version = Version {
                        name: format!("C++ {style}{cpu} ({name})"),
                        features,
                        fused,
                        branching: style != "loops",
                    };
                    objects.add(command, version);
                }
            }
        }
        seen.push(name);
    }
}

fn ispc(objects: &mut Objects, x86: bool) {
    let compiler = PathBuf::from(env::var_os("ISPC").unwrap_or("ispc".into()));
    if Command::new(&compiler).arg("--version").output().is_err() {
        return;
    }
    let targets: &[(&str, &str, bool)] = if x86 {
        &[
            ("sse2-i32x4", "", false),
            ("avx2-i32x8", "avx2,fma", false),
            ("avx2-i32x8", "avx2,fma", true),
            ("avx512skx-x16", "avx512", false),
        ]
    } else {
        &[
            ("neon-i32x4", "", false),
            ("neon-i32x8", "", false),
            ("neon-i32x8", "", true),
        ]
    };
    for &(target, features, fused) in targets {
        let mut command = Command::new(&compiler);
        command.args(["ispc/kernels.ispc", "-O3", "--pic", "--wno-perf"]);
        command.arg(format!("--target={target}"));
        if !fused {
            command.arg("--opt=disable-fma");
        }
        let version = Version {
            name: format!("ISPC {target}"),
            features,
            fused,
            branching: true,
        };
        objects.add(command, version);
    }
}
