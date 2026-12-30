//! `render --proof` and `verify`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The proof's own digest, to write proofs whose seal is right and whose content is not.
#[allow(dead_code)]
#[path = "../src/proof/sha256.rs"]
mod sha256;

const SEAL: &str = ",\n  \"body_sha256\": \"";
/// A render of two files that is over in a moment.
const SMALL: [&str; 7] = ["render", "--width", "32", "--height", "18", "--out", "out"];
const PROOF: &str = "out/proof.json";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("symplect3d-proof-{}-{stamp}-{id}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    /// A directory with a small render and its proof.
    fn proven() -> Self {
        let dir = Self::new();
        dir.render(&[], 0);
        dir
    }

    fn run(&self, args: &[&str], code: i32) -> Output {
        let output = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
            .current_dir(&self.0)
            .env("RAYON_NUM_THREADS", "2")
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(code), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
        if code != 0 {
            assert!(
                stderr.starts_with("symplect3d:") || stderr.starts_with('{'),
                "{stderr}"
            );
        }
        output
    }

    /// [Scratch::run] for a command that would not end without the guard it is there to
    /// test. It is not waited for longer than a minute.
    fn run_bounded(&self, args: &[&str], code: i32) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
            .current_dir(&self.0)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let start = Instant::now();
        while child.try_wait().unwrap().is_none() {
            if start.elapsed() > Duration::from_secs(60) {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("{args:?} does not end");
            }
            sleep(Duration::from_millis(5));
        }
        let output = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(code), "{args:?}: {stderr}");
        output
    }

    fn render(&self, more: &[&str], code: i32) -> Output {
        self.run(&[&SMALL[..], &["--proof"], more].concat(), code)
    }

    /// Runs `verify` and returns what it printed to stdout and stderr.
    fn verify(&self, proof: &str, code: i32) -> (String, String) {
        let output = self.run(&["verify", proof], code);
        (
            String::from_utf8(output.stdout).unwrap(),
            String::from_utf8(output.stderr).unwrap(),
        )
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.path(name)).unwrap()
    }

    fn text(&self, name: &str) -> String {
        fs::read_to_string(self.path(name)).unwrap()
    }

    fn flip_bit(&self, name: &str, at: usize) {
        let mut bytes = self.read(name);
        bytes[at] ^= 1;
        fs::write(self.path(name), bytes).unwrap();
    }

    /// Changes the proof and seals it again, as someone who knows the format can.
    fn forge(&self, from: &str, to: &str) {
        let text = self.text(PROOF);
        assert!(text.contains(from), "{from} is not in {text}");
        fs::write(self.path(PROOF), reseal(&text.replacen(from, to, 1))).unwrap();
    }

    /// The files of this directory and their contents.
    fn files(&self) -> Vec<(PathBuf, Vec<u8>)> {
        fn walk(dir: &Path, root: &Path, files: &mut Vec<(PathBuf, Vec<u8>)>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, root, files);
                } else {
                    let name = path.strip_prefix(root).unwrap().to_owned();
                    files.push((name, fs::read(path).unwrap()));
                }
            }
        }
        let mut files = Vec::new();
        walk(&self.0, &self.0, &mut files);
        files.sort();
        files
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn reseal(text: &str) -> String {
    let body = &text[..text.rfind(SEAL).unwrap()];
    format!("{body}{SEAL}{}\"\n}}\n", sha256::digest(body.as_bytes()))
}

/// The string that follows the first `"name": "` after `from`.
fn field<'a>(text: &'a str, from: &str, name: &str) -> &'a str {
    let text = &text[text.find(from).unwrap()..];
    let start = format!("\"{name}\": \"");
    let text = &text[text.find(&start).unwrap() + start.len()..];
    &text[..text.find('"').unwrap()]
}

/// The lines that report a problem.
fn failures(stdout: &str) -> Vec<&str> {
    stdout.lines().filter(|l| l.starts_with("FAIL")).collect()
}

#[test]
fn a_proof_verifies_with_every_kind_of_output() {
    for render in [
        &[
            "--frames",
            "2",
            "--qa-json",
            "out/report/qa.json",
            "--motion",
            "out/motion/m.flo",
            "--motion-backward",
            "--motion-masks",
            "--motion-background",
            "--samples",
            "2",
            "--shutter",
            "180",
            "--region",
            "3,2,20,10",
        ][..],
        &["--scene", "shore", "--pass", "split", "--fps", "24"],
        &["--pass", "timeline", "--frame", "239", "--frames", "2"],
        &["--pass", "clay", "--frame", "7", "--threads", "3"],
    ] {
        let dir = Scratch::new();
        let output = dir.run(
            &[&SMALL[..], &["--proof", "out/p.json"], render].concat(),
            0,
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("Wrote the proof of "));
        let before = dir.files();

        let (stdout, _) = dir.verify("out/p.json", 0);
        assert!(failures(&stdout).is_empty(), "{stdout}");
        assert!(stdout.contains("bit for bit"), "{stdout}");
        let files = before.len() - 1;
        let ok = stdout.lines().filter(|l| l.starts_with("ok    ")).count();
        assert_eq!(ok, files, "every output and nothing else: {stdout}");
        // The output does not depend on the number of threads, and verify writes nothing here.
        dir.run(&["verify", "--threads", "1", "out/p.json"], 0);
        assert_eq!(dir.files(), before);
    }
}

#[test]
fn a_proof_changes_no_output() {
    let options = [
        "--frames",
        "2",
        "--qa-json",
        "out/qa.json",
        "--motion",
        "out/m.flo",
    ];
    let plain = Scratch::new();
    let without = plain.run(&[&SMALL[..], &options].concat(), 0);
    let proven = Scratch::new();
    let with = proven.run(&[&SMALL[..], &options, &["--proof"]].concat(), 0);

    let mut files = proven.files();
    let proof = files
        .iter()
        .position(|(name, _)| name == Path::new("out/proof.json"))
        .expect("--proof without a path writes <out>/proof.json");
    files.remove(proof);
    assert_eq!(files, plain.files());

    // The same lines, apart from the times and the line about the proof.
    let lines = |output: &Output| {
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter(|line| !line.starts_with("Wrote the proof"))
            .map(|line| {
                let (start, end) = line.split_once(" in ").unwrap();
                format!("{start} {}", end.split_once('|').unwrap().1)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(lines(&without), lines(&with));
}

#[test]
fn a_changed_bit_in_a_png_fails() {
    let dir = Scratch::proven();
    let length = dir.read("out/beauty_0000.png").len();
    for at in [0, length / 2, length - 1] {
        dir.flip_bit("out/beauty_0000.png", at);
        let (stdout, stderr) = dir.verify(PROOF, 1);
        let failed = failures(&stdout);
        assert_eq!(failed.len(), 1, "{stdout}");
        assert!(
            failed[0].starts_with("FAIL  beauty_0000.png: the file differs"),
            "{stdout}"
        );
        assert!(stdout.contains("nothing was rendered"), "{stdout}");
        assert!(
            stderr.contains("verification failed with 1 problem"),
            "{stderr}"
        );
        dir.flip_bit("out/beauty_0000.png", at);
    }
    dir.verify(PROOF, 0);

    let mut longer = dir.read("out/clay_0000.png");
    longer.push(0);
    fs::write(dir.path("out/clay_0000.png"), longer).unwrap();
    let output = dir.run(&["verify", PROOF, "--errors", "json"], 1);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("\"code\": \"verify_failed\""), "{stderr}");
}

#[test]
fn a_changed_bit_in_the_proof_fails() {
    let dir = Scratch::proven();
    let text = dir.text(PROOF);
    // A space, a digit of a digest, a number of the QA, the seal and the last line break.
    let digest = field(&text, "\"artifacts\"", "sha256");
    let places = [
        text.find("\n  \"schema\"").unwrap() + 1,
        text.find(digest).unwrap(),
        text.find("\"beauty_crc32\": ").unwrap() + 16,
        text.find("\"body_sha256\": ").unwrap() + 20,
        text.len() - 1,
    ];
    for at in places {
        dir.flip_bit(PROOF, at);
        let (stdout, stderr) = dir.verify(PROOF, 1);
        assert!(
            stdout.contains("body_sha256") || stderr.contains("body_sha256"),
            "byte {at}: {stdout}{stderr}"
        );
        dir.flip_bit(PROOF, at);
    }
    dir.verify(PROOF, 0);
}

/// Settings that are changed in a proof with a right seal. Only a new render can tell.
#[test]
fn changed_settings_fail() {
    for (from, to, problem) in [
        ("\"samples\": 1", "\"samples\": 2", "a new render differs"),
        ("\"width\": 32", "\"width\": 33", "a new render differs"),
        (
            "\"frame\": 0,\n    \"frames\"",
            "\"frame\": 1,\n    \"frames\"",
            // The frame is part of the file names.
            "the settings do not make this file",
        ),
        (
            "\"sunset_pole_clouds\"",
            "\"snow_shore_macro\"",
            "a new render differs",
        ),
        (
            "\"region\": null",
            "\"region\": [0, 0, 8, 8]",
            "a new render differs",
        ),
        (
            "\"frames\": 1",
            "\"frames\": 2",
            "the proof does not list this output",
        ),
        (
            "\"pass\": \"both\"",
            "\"pass\": \"beauty\"",
            "the settings do not make this file",
        ),
    ] {
        let dir = Scratch::proven();
        dir.forge(from, to);
        let (stdout, _) = dir.verify(PROOF, 1);
        assert!(stdout.contains(problem), "{from} -> {to}: {stdout}");
    }
}

/// With one sample, the moment that a shutter picks is the start of the frame, so that the
/// files do not change and the proof still holds. With more samples they do.
#[test]
fn a_changed_shutter_fails_if_it_changes_the_files() {
    let shutter = ["\"shutter_degrees\": null", "\"shutter_degrees\": 360"];
    for (samples, code) in [("1", 0), ("4", 1)] {
        let dir = Scratch::new();
        dir.render(&["--samples", samples], 0);
        dir.forge(shutter[0], shutter[1]);
        dir.verify(PROOF, code);
    }
}

/// A file and its entry in the proof, changed to match each other, with a right seal. Only
/// comparing with a new render can find this.
#[test]
fn a_file_forged_with_its_proof_fails() {
    let dir = Scratch::proven();
    let text = dir.text(PROOF);
    let old = field(&text, "\"artifacts\"", "sha256").to_owned();
    let mut bytes = dir.read("out/beauty_0000.png");
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    fs::write(dir.path("out/beauty_0000.png"), &bytes).unwrap();
    dir.forge(&old, &sha256::digest(&bytes));

    let (stdout, _) = dir.verify(PROOF, 1);
    let failed = failures(&stdout);
    assert_eq!(failed.len(), 1, "{stdout}");
    assert!(
        failed[0].starts_with("FAIL  beauty_0000.png: a new render differs"),
        "{stdout}"
    );
}

#[test]
fn forged_qa_and_labels_fail() {
    let dir = Scratch::proven();
    let text = dir.text(PROOF);
    let hash = field(&text, "\"qa\"", "geometry_hash").to_owned();
    let proof = dir.read(PROOF);
    for (from, to, problem) in [
        (hash.as_str(), "0000000000000000", "FAIL  qa of frame 0"),
        ("\"pass\": true", "\"pass\": false", "FAIL  qa of frame 0"),
        (
            "\"clay_max_chroma_diff\": 0",
            "\"clay_max_chroma_diff\": 1",
            "FAIL  qa of frame 0",
        ),
        ("\"computed\"", "\"measured\"", "FAIL  data_origin"),
        (
            "\"deterministic_cpu\"",
            "\"estimated\"",
            "FAIL  simulation_mode",
        ),
        ("\"procedural\"", "\"captured\"", "FAIL  content"),
        (
            "\"approximations\": []",
            "\"approximations\": [\"motion_background\"]",
            "FAIL  approximations",
        ),
        (
            "\"role\": \"beauty\"",
            "\"role\": \"clay\"",
            "FAIL  beauty_0000.png: the proof calls it",
        ),
        (
            "\"path\": \"clay_0000.png\"",
            "\"path\": \"beauty_0000.png\"",
            "FAIL  beauty_0000.png: the proof lists it twice",
        ),
    ] {
        dir.forge(from, to);
        let (stdout, _) = dir.verify(PROOF, 1);
        assert!(stdout.contains(problem), "{from} -> {to}: {stdout}");
        fs::write(dir.path(PROOF), &proof).unwrap();
    }
}

#[test]
fn a_missing_file_fails() {
    let dir = Scratch::proven();
    fs::remove_file(dir.path("out/clay_0000.png")).unwrap();
    let (stdout, _) = dir.verify(PROOF, 1);
    assert_eq!(
        failures(&stdout),
        ["FAIL  clay_0000.png: the file is missing"]
    );
    fs::create_dir(dir.path("out/clay_0000.png")).unwrap();
    let (stdout, _) = dir.verify(PROOF, 1);
    assert!(stdout.contains("not a regular file"), "{stdout}");

    let (_, stderr) = dir.verify("out/none.json", 1);
    assert!(stderr.contains("cannot read out/none.json"), "{stderr}");
}

#[test]
fn unsafe_paths_stop_before_anything_is_rendered() {
    let dir = Scratch::proven();
    let proof = dir.read(PROOF);
    // Outside the directory of the proof, so that reading it would be wrong.
    fs::copy(dir.path("out/beauty_0000.png"), dir.path("beauty_0000.png")).unwrap();
    for path in [
        "../beauty_0000.png",
        "/etc/hosts",
        "a/../beauty_0000.png",
        "..",
        "./beauty_0000.png",
        "..\\\\beauty_0000.png",
        "C:/beauty_0000.png",
        ".. /beauty_0000.png",
        "beauty_0000.png\\u0000",
        "",
    ] {
        for (from, to) in [
            (
                "\"path\": \"beauty_0000.png\"",
                format!("\"path\": \"{path}\""),
            ),
            ("\"out_dir\": \".\"", format!("\"out_dir\": \"{path}\"")),
            ("\"qa_json\": null", format!("\"qa_json\": \"{path}\"")),
            (
                "\"motion\": null",
                format!(
                    "\"motion\": {{\"path\": \"{path}\", \"background\": false, \
                     \"backward\": false, \"masks\": false}}"
                ),
            ),
        ] {
            dir.forge(from, &to);
            let (stdout, stderr) = dir.verify(PROOF, 1);
            assert!(stdout.contains("unsafe path"), "{to}: {stdout}{stderr}");
            assert!(!stdout.contains("ok    "), "{to}: {stdout}");
            assert!(stderr.contains("nothing was rendered"), "{to}: {stderr}");
            fs::write(dir.path(PROOF), &proof).unwrap();
        }
    }
    dir.verify(PROOF, 0);
}

#[cfg(unix)]
#[test]
fn symbolic_links_fail() {
    use std::os::unix::fs::symlink;

    // A link to a file with the right content.
    let dir = Scratch::proven();
    fs::rename(dir.path("out/beauty_0000.png"), dir.path("elsewhere.png")).unwrap();
    symlink(dir.path("elsewhere.png"), dir.path("out/beauty_0000.png")).unwrap();
    let (stdout, _) = dir.verify(PROOF, 1);
    assert!(stdout.contains("symbolic link"), "{stdout}");
    assert!(!stdout.contains("ok    "), "{stdout}");

    // A link to a directory on the way to a file.
    let dir = Scratch::new();
    dir.run(
        &[
            "render", "--width", "32", "--height", "18", "--out", "out/a", "--proof", PROOF,
        ],
        0,
    );
    fs::rename(dir.path("out/a"), dir.path("moved")).unwrap();
    symlink(dir.path("moved"), dir.path("out/a")).unwrap();
    let (stdout, _) = dir.verify(PROOF, 1);
    assert!(stdout.contains("symbolic link"), "{stdout}");
    assert!(!stdout.contains("ok    "), "{stdout}");

    // A link to the proof.
    let dir = Scratch::proven();
    fs::rename(dir.path(PROOF), dir.path("out/real.json")).unwrap();
    symlink("real.json", dir.path(PROOF)).unwrap();
    let (_, stderr) = dir.verify(PROOF, 1);
    assert!(stderr.contains("not a regular file"), "{stderr}");

    // `render` does not write a proof of a file that it reaches through a link.
    let dir = Scratch::new();
    fs::create_dir(dir.path("out")).unwrap();
    symlink("../target.png", dir.path("out/clay_0000.png")).unwrap();
    let output = dir.render(&[], 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("symbolic link"));
    assert!(!dir.path("target.png").exists());
    assert!(!dir.path("out/beauty_0000.png").exists());
    symlink("../target.json", dir.path(PROOF)).unwrap();
    fs::remove_file(dir.path("out/clay_0000.png")).unwrap();
    dir.render(&[], 2);
    assert!(!dir.path("target.json").exists());
}

#[test]
fn broken_proofs_fail() {
    let dir = Scratch::proven();
    let proof = dir.read(PROOF);
    for (from, to, problem) in [
        (
            "\"schema_version\": 1",
            "\"schema_version\": 2",
            "schema_version 2",
        ),
        (
            "\"width\": 32",
            "\"width\": 32, \"note\": 1",
            "unknown field",
        ),
        ("\"width\": 32", "\"width\": 0", "invalid proof"),
        ("\"frames\": 1", "\"frames\": 0", "invalid proof"),
        (
            "\"frames\": 1",
            "\"frames\": 1000000",
            "frames must be at most",
        ),
        (
            "\"threads\": 2",
            "\"threads\": 0",
            "threads is out of range",
        ),
        (
            "\"scene\": \"sunset_pole_clouds\"",
            "\"scene\": \"pole\"",
            "unknown scene",
        ),
        ("\"pass\": \"both\"", "\"pass\": \"all\"", "unknown pass"),
        (
            "\"shutter_degrees\": null",
            "\"shutter_degrees\": 7",
            "divide 360",
        ),
        (
            "\"region\": null",
            "\"region\": [0, 0, 99, 1]",
            "invalid proof",
        ),
    ] {
        dir.forge(from, to);
        let output = dir.run(&["verify", PROOF, "--errors", "json"], 1);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("\"code\": \"invalid_proof\""),
            "{to}: {stderr}"
        );
        assert!(stderr.contains(problem), "{to}: {stderr}");
        fs::write(dir.path(PROOF), &proof).unwrap();
    }
    for text in ["", "{", "[]", "not JSON"] {
        fs::write(dir.path(PROOF), text).unwrap();
        let (_, stderr) = dir.verify(PROOF, 1);
        assert!(stderr.contains("invalid proof"), "{stderr}");
    }
    fs::write(dir.path(PROOF), [0xff, 0xfe]).unwrap();
    let (_, stderr) = dir.verify(PROOF, 1);
    assert!(stderr.contains("not UTF-8"), "{stderr}");

    for args in [
        &["verify"][..],
        &["verify", PROOF, PROOF],
        &["verify", PROOF, "--width", "8"],
        &["verify", PROOF, "--threads", "0"],
        &["verify", "--threads", "1"],
    ] {
        dir.run(args, 2);
    }
}

#[test]
fn a_render_that_cannot_be_proven_writes_nothing() {
    let dir = Scratch::new();
    for (args, problem) in [
        (&["--qa-json", "qa.json"][..], "in its directory or below"),
        (&["--motion", "motion/m.flo"], "in its directory or below"),
        (
            &["--qa-json", "out/../qa.json"],
            "in its directory or below",
        ),
        (&["proof.txt"], "ends in .json"),
        (&["out/deeper/proof.json"], "in its directory or below"),
        (&["--frames", "10001"], "at most 10000 frames"),
    ] {
        let output = dir.render(args, 2);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(problem), "{args:?}: {stderr}");
        assert!(fs::read_dir(&dir.0).unwrap().next().is_none(), "{args:?}");
    }
    let output = dir.render(&["--qa-json", "out/proof.json"], 2);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("are the same file"), "{stderr}");
    assert!(!dir.path(PROOF).exists());
}

/// A proof can be shared: it says nothing about the machine or its user.
#[test]
fn a_proof_holds_no_paths_of_the_machine() {
    let dir = Scratch::new();
    let out = dir.path("abs");
    let proof = dir.path("abs/proof.json");
    dir.run(
        &[
            "render",
            "--width",
            "32",
            "--height",
            "18",
            "--out",
            out.to_str().unwrap(),
            "--qa-json",
            dir.path("abs/qa.json").to_str().unwrap(),
            "--proof",
            proof.to_str().unwrap(),
        ],
        0,
    );
    let text = dir.text("abs/proof.json");
    let root = dir.0.file_name().unwrap().to_str().unwrap();
    assert!(!text.contains(root), "{text}");
    for name in ["HOME", "USER", "USERNAME"] {
        if let Ok(value) = std::env::var(name) {
            // Short names such as "ci" are also parts of words.
            assert!(value.len() < 4 || !text.contains(&value), "{name}: {text}");
        }
    }
    assert!(text.contains("\"out_dir\": \".\""), "{text}");
    assert!(text.contains("\"qa_json\": \"qa.json\""), "{text}");
    // A proof stays valid when its directory moves.
    fs::rename(&out, dir.path("moved")).unwrap();
    dir.verify("moved/proof.json", 0);
}

#[test]
fn approximate_motion_is_labelled() {
    let dir = Scratch::new();
    dir.render(&["--motion", "out/m.flo", "--motion-background"], 0);
    let text = dir.text(PROOF);
    assert!(text.contains("\"simulation_mode\": \"deterministic_cpu\""));
    let approximations = "\"approximations\": [\n    \"motion_background\"\n  ]";
    assert!(text.contains(approximations), "{text}");
    // The first one is that of the whole proof.
    assert_eq!(field(&text, "{", "data_origin"), "computed_approximate");
    for (role, origin) in [
        ("beauty", "computed"),
        ("ids", "computed"),
        ("flow", "computed_approximate"),
        ("flow_mask", "computed_approximate"),
    ] {
        let from = format!("\"role\": \"{role}\"");
        assert_eq!(field(&text, &from, "data_origin"), origin, "{role}");
    }
    dir.verify(PROOF, 0);
}

/// The seal is reported even if the change stops the render.
#[test]
fn a_broken_seal_is_said_before_anything_else_fails() {
    let dir = Scratch::proven();
    let text = dir.text(PROOF);
    for (from, to) in [
        ("\"threads\": 2", "\"threads\": 0"),
        ("\"sunset_pole_clouds\"", "\"runset_pole_clouds\""),
    ] {
        assert!(text.contains(from), "{from} is not in {text}");
        fs::write(dir.path(PROOF), text.replacen(from, to, 1)).unwrap();
        let (stdout, stderr) = dir.verify(PROOF, 1);
        assert!(stdout.contains("body_sha256"), "{to}: {stdout}{stderr}");
    }
}

#[test]
fn a_render_that_fails_midway_leaves_no_proof() {
    let dir = Scratch::new();
    let mut child = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
        .current_dir(&dir.0)
        .args(["render", "--width", "8", "--height", "8", "--out", "out"])
        .args(["--frames", "1000", "--proof"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // The outputs have passed their checks once the first frame is there. Then a directory
    // takes the name of the last one.
    while !dir.path("out/clay_0000.png").is_file() {
        assert!(child.try_wait().unwrap().is_none(), "the render has ended");
        sleep(Duration::from_millis(1));
    }
    fs::create_dir(dir.path("out/beauty_0999.png")).unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(1));
    assert!(dir.path("out/beauty_0998.png").is_file());
    assert!(!dir.path(PROOF).exists());
}

#[test]
fn verify_removes_its_temporary_directory() {
    let dir = Scratch::proven();
    let verify = |temp: &str, code: i32| {
        let temp = dir.path(temp);
        let output = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
            .current_dir(&dir.0)
            .envs(["TMPDIR", "TMP", "TEMP"].map(|name| (name, &temp)))
            .args(["verify", PROOF])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert_eq!(output.status.code(), Some(code), "{stderr}");
        stderr
    };
    let left = || fs::read_dir(dir.path("tmp")).unwrap().count();
    // It does use the directory it is given.
    assert!(verify("absent", 1).contains("temporary directory"));
    fs::create_dir(dir.path("tmp")).unwrap();
    verify("tmp", 0);
    assert_eq!(left(), 0);
    // After a new render that differs, and after settings that cannot be rendered.
    dir.forge("\"samples\": 1", "\"samples\": 2");
    verify("tmp", 1);
    assert_eq!(left(), 0);
    dir.forge("\"sunset_pole_clouds\"", "\"no_such_scene\"");
    verify("tmp", 1);
    assert_eq!(left(), 0);
}

#[cfg(unix)]
#[test]
fn a_directory_without_access_is_not_an_invalid_proof() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Scratch::new();
    dir.render(&["proof.json"], 0);
    let out = dir.path("out");
    let allow = |mode| fs::set_permissions(&out, fs::Permissions::from_mode(mode)).unwrap();
    allow(0o000);
    // The superuser can read it anyway.
    if fs::read_dir(&out).is_err() {
        let output = dir.run(&["verify", "proof.json", "--errors", "json"], 1);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.contains("invalid_proof"), "{stderr}");
        assert!(stderr.contains("cannot check"), "{stderr}");
    }
    allow(0o755);
}

#[test]
fn files_are_compared_before_anything_is_rendered() {
    let dir = Scratch::proven();
    assert!(dir.verify(PROOF, 0).0.contains("note  rendering 1 frames"));
    dir.flip_bit("out/clay_0000.png", 40);
    let (stdout, _) = dir.verify(PROOF, 1);
    assert!(!stdout.contains("note  rendering"), "{stdout}");
    assert!(stdout.contains("nothing was rendered"), "{stdout}");
}

#[test]
fn more_work_than_the_limit_is_not_rendered() {
    let dir = Scratch::proven();
    let limit = |max: &str, code| dir.run(&["verify", PROOF, "--max-work", max], code);
    // 32 x 18 pixels, one sample, one frame.
    limit("576", 0);
    let output = limit("575", 2);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("pass --max-work 576"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("rendering"));
    limit("-1", 2);
    // Without the option, a small proof cannot ask for years of work.
    dir.forge("\"width\": 32", "\"width\": 8192");
    dir.forge("\"height\": 18", "\"height\": 8192");
    dir.forge("\"samples\": 1", "\"samples\": 16777216");
    dir.run_bounded(&["verify", PROOF], 2);
}

#[test]
fn a_shutter_counts_toward_the_work_limit() {
    let dir = Scratch::new();
    dir.render(
        &["--region", "0,0,1,1", "--samples", "2", "--shutter", "180"],
        0,
    );
    // One pixel, but a frame of the scene for every sample. The files still match, so only
    // the limit keeps it from being rendered.
    dir.forge("\"samples\": 2", "\"samples\": 131072");
    let output = dir.run_bounded(&["verify", PROOF], 2);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--max-work 34359738368"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("rendering"));
}

#[test]
fn a_file_listed_twice_is_not_read_again() {
    let dir = Scratch::proven();
    // The second entry has the size and digest of the clay, which the beauty file has not.
    dir.forge(
        "\"path\": \"clay_0000.png\"",
        "\"path\": \"beauty_0000.png\"",
    );
    let (stdout, _) = dir.verify(PROOF, 1);
    assert_eq!(
        failures(&stdout),
        ["FAIL  beauty_0000.png: the proof lists it twice"],
        "{stdout}"
    );
}

#[test]
fn a_proof_is_not_made_of_a_gpu_render() {
    let dir = Scratch::new();
    for more in [&["--gpu"][..], &["--gpu", "--gpu-allow-software"]] {
        let output = dir.render(more, 2);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--proof cannot be used with --gpu"),
            "{stderr}"
        );
        assert!(dir.files().is_empty());
    }
}

#[test]
fn verify_keeps_one_frame_in_its_temporary_directory() {
    let dir = Scratch::new();
    dir.run(
        &[
            "render", "--width", "8", "--height", "8", "--frames", "300", "--out", "out", "--proof",
        ],
        0,
    );
    let temp = dir.path("tmp");
    fs::create_dir(&temp).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
        .current_dir(&dir.0)
        .envs(["TMPDIR", "TMP", "TEMP"].map(|name| (name, &temp)))
        .args(["verify", PROOF])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let mut most = 0;
    let status = loop {
        let inside = fs::read_dir(&temp).unwrap().flatten();
        let files = inside
            .map(|dir| fs::read_dir(dir.path()).map_or(0, Iterator::count))
            .sum();
        most = most.max(files);
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        sleep(Duration::from_millis(1));
    };
    assert!(status.success());
    // All frames together are 600 files.
    assert!((1..=20).contains(&most), "{most} files at once");
}

#[test]
fn outputs_that_cannot_be_read_back_are_refused_before_rendering() {
    let dir = Scratch::new();
    fs::create_dir_all(dir.path("out/clay_0000.png")).unwrap();
    let output = dir.render(&[], 2);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("regular files"), "{stderr}");
    assert!(!dir.path("out/beauty_0000.png").exists());
    // A name that would reorder the text of a terminal.
    dir.render(&["--qa-json", "out/x\u{202e}gnp.json"], 2);
}

#[cfg(unix)]
#[test]
fn a_fifo_does_not_hold_anything_up() {
    let dir = Scratch::proven();
    let fifo = dir.path("out/clay_0000.png");
    fs::remove_file(&fifo).unwrap();
    assert!(Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    // Reading or writing a FIFO waits for its other end, which never comes.
    let output = dir.run_bounded(&["verify", PROOF], 1);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("not a regular file"), "{stdout}");
    dir.run_bounded(&[&SMALL[..], &["--proof"]].concat(), 2);
}
