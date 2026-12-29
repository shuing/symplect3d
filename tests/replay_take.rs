//! The collision of examples/impact_take.rs, drawn from its files in any order, and what the
//! format of these files refuses.

use std::fs;
use std::io;
use std::path::Path;

use symplect3d::glam::{Quat, Vec2, Vec3};
use symplect3d::qa::QaReport;
use symplect3d::rigid::ContactEvent;

// Only `main` is not used here. Cargo does not tell a test where the program of an example is.
#[allow(dead_code)]
#[path = "../examples/impact_take.rs"]
mod example;

use example::{impact, take};
use impact::{Bake, CASE, PAD};
use take::{Case, Pose, Snapshot};

const TICK: u32 = 7;
/// Words of the header and of one pose.
const HEADER: usize = 12;
const POSE: usize = 8;

fn with_folder(name: &str, test: impl FnOnce(&Path)) {
    let folder = std::env::temp_dir().join(format!("replay_take-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir(&folder).unwrap();
    test(&folder);
    fs::remove_dir_all(&folder).unwrap();
}

/// Names and contents of all files in a folder.
fn contents(folder: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_type().unwrap().is_file())
        .map(|entry| {
            let name = entry.file_name().into_string().unwrap();
            (name, fs::read(entry.path()).unwrap())
        })
        .collect();
    files.sort();
    files
}

fn event_bits(events: &[ContactEvent]) -> Vec<(u32, Option<u32>, [u32; 13])> {
    let bits = |e: &ContactEvent| {
        let vectors = [e.position, e.normal, e.slip, e.friction_impulse];
        let mut bits = [e.impulse.to_bits(); 13];
        for (to, from) in bits.iter_mut().zip(vectors.iter().flat_map(Vec3::as_ref)) {
            *to = from.to_bits();
        }
        (e.bodies.0, e.bodies.1, bits)
    };
    events.iter().map(bits).collect()
}

/// Everything that a frame shows or reports, as bits.
#[derive(PartialEq)]
struct Drawn {
    tick: u32,
    events: Vec<(u32, Option<u32>, [u32; 13])>,
    geometry: Vec<(u16, u32)>,
    geometry_hash: u64,
    beauty: Vec<u8>,
    clay: Vec<u8>,
}

fn draw(folder: &Path, tick: u32) -> Drawn {
    let frame = Snapshot::load(&impact::path(folder, tick), CASE, tick).unwrap();
    let pair = impact::render(&frame, 96, 54, 2).unwrap();
    let qa = QaReport::evaluate("impact_take", tick, &pair);
    assert!(qa.pass, "{}", qa.to_json());
    Drawn {
        tick,
        events: event_bits(&frame.events),
        geometry: pair
            .geometry
            .iter()
            .map(|g| (g.surface_id, g.depth.to_bits()))
            .collect(),
        geometry_hash: pair.geometry_hash,
        beauty: pair.beauty.rgb,
        clay: pair.clay.rgb,
    }
}

fn draw_all(folder: &Path, ticks: &[u32], threads: usize) -> Vec<Drawn> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| ticks.iter().map(|&tick| draw(folder, tick)).collect())
}

#[test]
fn frames_have_the_same_bits_in_every_order() {
    with_folder("order", |folder| {
        let first = impact::bake(folder).unwrap();
        let ticks: Vec<u32> = (first - 3..first + 3).chain([first + PAD]).collect();
        let before = contents(folder);
        assert_eq!(before.len() as u32, first + PAD + 1);

        let forward = draw_all(folder, &ticks, 1);
        for d in &forward {
            for id in 1..=3 {
                assert!(d.geometry.iter().any(|g| g.0 == id), "{id} at {}", d.tick);
            }
            assert_eq!(d.events.is_empty(), d.tick != first, "tick {}", d.tick);
        }
        let contact = &forward[3];
        assert!(contact.events.iter().all(|e| (e.0, e.1) == (0, Some(1))));
        // Frames that never change would agree in every order.
        for pair in forward.windows(2) {
            assert_ne!(pair[0].geometry_hash, pair[1].geometry_hash);
            assert!(pair[0].beauty != pair[1].beauty && pair[0].clay != pair[1].clay);
        }

        let mut reverse = ticks.clone();
        reverse.reverse();
        let shuffled = [4, 0, 6, 3, 1, 5, 2, 3].map(|i: usize| ticks[i]);
        for (order, threads) in [(&reverse[..], 1), (&reverse[..], 4), (&shuffled[..], 3)] {
            for again in draw_all(folder, order, threads) {
                let i = ticks.iter().position(|&t| t == again.tick).unwrap();
                let (tick, once) = (again.tick, &forward[i]);
                assert_eq!(again.events, once.events, "events of tick {tick}");
                assert!(again.geometry == once.geometry, "geometry of tick {tick}");
                assert_eq!(again.geometry_hash, once.geometry_hash, "tick {tick}");
                assert!(again.beauty == once.beauty, "Beauty of tick {tick}");
                assert!(again.clay == once.clay, "Clay of tick {tick}");
            }
        }
        assert!(contents(folder) == before, "drawing changed a file");
    });
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn files_and_frames_never_change() {
    // An intended change of the solver or the recipe may update these values. Increase the
    // version of the case with it, or files from before the change still load.
    let expected = (
        56,
        [
            0xf08f_9927_721e_5be8,
            0xea46_6f55_4245_38eb,
            0x93ee_a745_5ce4_4d91,
            0x75b9_c9c6_6528_44c1,
        ],
    );
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        with_folder(&format!("pinned-{threads}"), |folder| {
            let first = pool.install(|| impact::bake(folder)).unwrap();
            let files = contents(folder).into_iter().flat_map(|(_, bytes)| bytes);
            let frame = draw_all(folder, &[first], threads).remove(0);
            let hashes = [
                fnv(files),
                frame.geometry_hash,
                fnv(frame.beauty),
                fnv(frame.clay),
            ];
            let found = (first, hashes);
            assert_eq!(found, expected, "{threads} threads: {found:#x?}");
        });
    }
}

#[test]
fn files_hold_the_bits_of_the_simulation() {
    with_folder("bake", |folder| {
        let first = impact::bake(folder).unwrap();
        let mut live = Bake::new().unwrap();
        let mut history = 0;
        with_folder("live", |other| {
            for tick in 0..=first + PAD {
                if tick > 0 {
                    live.advance(&impact::flat, &impact::path(other, tick))
                        .unwrap();
                }
                let saved = Snapshot::load(&impact::path(folder, tick), CASE, tick).unwrap();
                for (pose, body) in saved.poses.iter().zip(live.world.bodies()) {
                    let bits = |p: Vec3, q: Quat| {
                        (
                            p.to_array().map(f32::to_bits),
                            q.to_array().map(f32::to_bits),
                        )
                    };
                    assert_eq!(
                        bits(pose.position, pose.orientation),
                        bits(body.position(), body.orientation()),
                        "tick {tick}"
                    );
                    // The corners are drawn around the pose, so it must be their centre.
                    assert_eq!(body.shape().centre_of_mass(), Vec3::ZERO);
                }
                history += live.frame.events.len() as u32;
                assert_eq!(saved.poses.len(), live.world.bodies().len());
                assert_eq!(event_bits(&saved.events), event_bits(&live.frame.events));
                assert_eq!((saved.tick, saved.history), (tick, history));
                assert_eq!((saved.next_id, saved.rng), (2, live.frame.rng));
            }
        });
        assert!(history > 0);
    });
}

#[test]
fn a_rejected_step_changes_neither_the_state_nor_the_files() {
    let hole = |_: Vec2| (f32::NAN, Vec3::Y);
    with_folder("control", |control| {
        let first = impact::bake(control).unwrap();
        with_folder("rejected", |folder| {
            let path = |tick| impact::path(folder, tick);
            let mut bake = Bake::new().unwrap();
            bake.frame.save(&path(0)).unwrap();
            for tick in 1..first {
                bake.advance(&impact::flat, &path(tick)).unwrap();
            }
            // The next step is the one with the contacts. Its place holds a valid file.
            fs::copy(path(first - 1), path(first)).unwrap();
            fs::create_dir_all(folder.join("folder/in the way")).unwrap();
            let state = |bake: &Bake| (bake.world.state_hash(), bake.frame.encode().unwrap());
            let (before, files) = (state(&bake), contents(folder));

            let error = bake.advance(&hole, &path(first)).unwrap_err();
            assert!(error.to_string().contains("finite height"), "{error}");
            assert!(state(&bake) == before, "the solver refused the step");
            assert!(contents(folder) == files, "the solver refused the step");

            // The solver accepts this one, but its file cannot get its name.
            bake.advance(&impact::flat, &folder.join("folder"))
                .unwrap_err();
            assert!(state(&bake) == before, "the file was not written");
            assert!(contents(folder) == files, "the file was not written");

            for tick in first..=first + PAD {
                bake.advance(&impact::flat, &path(tick)).unwrap();
            }
            assert!(contents(folder) == contents(control), "after a retry");
        });
    });
}

/// Three bodies, one contact with the ground and one between two bodies.
fn sample() -> Snapshot {
    let pose = |id, x| Pose {
        id,
        position: Vec3::new(x, -0.0, f32::from_bits(1)),
        orientation: Quat::from_xyzw(0.0, 0.6, -0.0, -0.8),
    };
    let contact = |bodies| ContactEvent {
        bodies,
        position: Vec3::new(-0.0, 1.5, f32::MAX),
        normal: Vec3::NEG_X,
        slip: Vec3::new(f32::MIN_POSITIVE, 0.1, -0.2),
        impulse: 0.3,
        friction_impulse: Vec3::new(0.0, -0.0, 7.0),
    };
    Snapshot {
        case: CASE,
        tick: TICK,
        next_id: 9,
        rng: 0xfeed_beef,
        history: 5,
        poses: vec![pose(0, 1.0), pose(4, 2.0), pose(8, 3.0)],
        events: vec![contact((4, None)), contact((0, Some(8)))],
    }
}

fn refusal(bytes: &[u8]) -> String {
    let error = Snapshot::decode(bytes, CASE, TICK).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
    error.to_string()
}

/// Exchanges one word and repairs the CRC, so that only the word can be refused.
fn with_word(bytes: &[u8], word: usize, value: u32) -> Vec<u8> {
    let mut bytes = bytes[..bytes.len() - 4].to_vec();
    bytes[4 * word..][..4].copy_from_slice(&value.to_le_bytes());
    let crc = crc32fast::hash(&bytes);
    bytes.extend(crc.to_le_bytes());
    bytes
}

#[test]
fn the_layout_is_fixed_and_keeps_every_bit() {
    let bytes = sample().encode().unwrap();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(&bytes[..8], b"TAKE\x01\0\0\0");
    assert_eq!(&bytes[8..12], b"IMP1");
    let (dt, gravity) = ((1.0_f32 / 240.0).to_bits(), (-9.81_f32).to_bits());
    assert_eq!(
        words[3..HEADER],
        [dt, gravity, 237, TICK, 9, 0xfeed_beef, 5, 3, 2]
    );
    let second = [4, 0x4000_0000, 0x8000_0000, 1, 0, 0x3f19_999a, 0x8000_0000];
    assert_eq!(words[HEADER + POSE..][..7], second);
    let ground = [4, u32::MAX, 0x8000_0000, 0x3fc0_0000, 0x7f7f_ffff];
    assert_eq!(words[HEADER + 3 * POSE..][..5], ground);
    assert_eq!(words.len(), HEADER + 3 * POSE + 2 * 15 + 1);
    let end = bytes.len() - 4;
    assert_eq!(words[words.len() - 1], crc32fast::hash(&bytes[..end]));

    let back = Snapshot::decode(&bytes[..], CASE, TICK).unwrap();
    assert_eq!(event_bits(&back.events), event_bits(&sample().events));
    assert!(back.encode().unwrap() == bytes);
    assert!(with_word(&bytes, 0, words[0]) == bytes);
}

#[test]
fn damaged_and_foreign_files_are_refused() {
    let bytes = sample().encode().unwrap();
    for end in 0..bytes.len() {
        let error = Snapshot::decode(&bytes[..end], CASE, TICK).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof, "{end} bytes");
    }
    assert_eq!(
        refusal(&[&bytes[..], &[0]].concat()),
        "bytes follow the snapshot"
    );
    for i in 0..bytes.len() {
        for bit in 0..8 {
            let mut damaged = bytes.clone();
            damaged[i] ^= 1 << bit;
            assert!(
                Snapshot::decode(&damaged[..], CASE, TICK).is_err(),
                "bit {bit} of byte {i}"
            );
        }
    }
    let crc = "its numbers do not match their CRC";
    let mut damaged = bytes.clone();
    damaged[4 * HEADER + 5] ^= 1;
    assert_eq!(refusal(&damaged), crc);

    for (word, value) in [(0, 0), (1, 0), (1, 2)] {
        let error = refusal(&with_word(&bytes, word, value));
        assert_eq!(error, "not a snapshot of this format version");
    }
    let foreign = "it belongs to another case or tick";
    for word in 2..7 {
        assert_eq!(refusal(&with_word(&bytes, word, 1)), foreign, "word {word}");
    }
    let faster = Case {
        dt: 1.0 / 120.0,
        ..CASE
    };
    for (case, tick) in [(faster, TICK), (CASE, TICK + 1)] {
        let error = Snapshot::decode(&bytes[..], case, tick).unwrap_err();
        assert_eq!(error.to_string(), foreign);
    }
}

#[test]
fn counts_are_refused_before_the_rest_is_read() {
    let bytes = sample().encode().unwrap();
    let many = "too many poses or contacts";
    for (poses, contacts, reason) in [
        (4097, 0, many),
        (0, 16385, many),
        (u32::MAX, u32::MAX, many),
        (0x0800_0000, 0, many),
        // Each count alone is allowed.
        (4096, 16384, "the snapshot is too large"),
    ] {
        let mut wrong = with_word(&with_word(&bytes, 10, poses), 11, contacts);
        wrong.resize(1 << 21, 0);
        let mut rest = &wrong[..];
        let error = Snapshot::decode(&mut rest, CASE, TICK).unwrap_err();
        assert_eq!(error.to_string(), reason, "{poses} and {contacts}");
        assert_eq!(wrong.len() - rest.len(), 4 * HEADER);
    }
    // Fewer than there are.
    assert!(Snapshot::decode(&with_word(&bytes, 10, 2)[..], CASE, TICK).is_err());

    let mut crowd = sample();
    crowd.events = vec![crowd.events[0]; 16385];
    crowd.history = 16385;
    assert_eq!(crowd.encode().unwrap_err().to_string(), many);
}

#[test]
fn wrong_numbers_are_refused_even_with_a_matching_crc() {
    let bytes = sample().encode().unwrap();
    let ids = "pose IDs must rise and stay below the next ID";
    let second = HEADER + POSE;
    // The same as the one before, lower than the one after, and the next ID.
    for (word, id) in [(second, 0), (second, 8), (second + POSE, 9)] {
        assert_eq!(refusal(&with_word(&bytes, word, id)), ids, "{word}: {id}");
    }
    let contacts = HEADER + 3 * POSE;
    let bodies = "a contact names the wrong bodies";
    for (word, id) in [
        (contacts, 5),
        (contacts, u32::MAX),
        (contacts + 1, 4),
        (contacts + 16, 5),
    ] {
        assert_eq!(
            refusal(&with_word(&bytes, word, id)),
            bodies,
            "{word}: {id}"
        );
    }
    assert_eq!(
        refusal(&with_word(&bytes, 9, 1)),
        "fewer contacts so far than in this tick"
    );

    let pose = "a pose needs a finite position and a unit rotation";
    let contact = "a contact is not finite";
    let poses = (0..3).flat_map(|i| (1..POSE).map(move |j| (HEADER + i * POSE + j, pose)));
    let points = (0..2).flat_map(|i| (2..15).map(move |j| (contacts + i * 15 + j, contact)));
    for (word, reason) in poses.chain(points) {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let wrong = with_word(&bytes, word, value.to_bits());
            assert_eq!(refusal(&wrong), reason, "word {word}: {value}");
        }
    }
    let long = with_word(&bytes, HEADER + 7, 1.0_f32.to_bits());
    assert_eq!(refusal(&long), pose);
}

#[test]
fn a_refused_snapshot_never_replaces_a_valid_file() {
    with_folder("save", |folder| {
        let path = impact::path(folder, TICK);
        // Left by a run that was stopped, under the first name that this process tries.
        let part = path.with_extension(format!("{}-0.part", std::process::id()));
        fs::write(&part, "keep").unwrap();
        fs::write(&path, "old").unwrap();
        sample().save(&path).unwrap();
        let files = contents(folder);
        assert_eq!(files.len(), 2);
        assert!(fs::read(&path).unwrap() == sample().encode().unwrap());
        assert_eq!(fs::read(&part).unwrap(), b"keep");

        type Spoil = fn(&mut Snapshot);
        let wrong: [(&str, Spoil); 6] = [
            ("NaN", |s| s.poses[1].position.y = f32::NAN),
            ("infinity", |s| s.events[1].impulse = f32::INFINITY),
            ("time step", |s| s.case.dt = f32::NAN),
            ("the same ID twice", |s| s.poses[1].id = 0),
            ("history", |s| s.history = 0),
            ("too many", |s| s.poses = vec![s.poses[0].clone(); 4097]),
        ];
        for (what, spoil) in wrong {
            let mut snapshot = sample();
            spoil(&mut snapshot);
            let error = snapshot.save(&path).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{what}");
            assert!(contents(folder) == files, "{what}");
        }

        // A complete file that cannot get its name does not stay under the other one.
        fs::create_dir_all(folder.join("folder/in the way")).unwrap();
        sample().save(&folder.join("folder")).unwrap_err();
        assert!(contents(folder) == files);
        Snapshot::load(&folder.join("folder"), CASE, TICK).unwrap_err();
        assert!(Snapshot::load(&path, CASE, TICK).is_ok());
        #[cfg(unix)]
        {
            let link = folder.join("link");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            let error = Snapshot::load(&link, CASE, TICK).unwrap_err();
            assert_eq!(error.to_string(), "it is not a regular file");
        }
    });
}

fn program(folder: &Path, op: &str, ticks: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let args = [&[op, folder.to_str().unwrap()], ticks].concat();
    example::run(&args.into_iter().map(String::from).collect::<Vec<_>>())
}

#[test]
fn the_program_never_writes_through_a_link_to_a_snapshot() {
    with_folder("program", |folder| {
        program(folder, "bake", &[]).unwrap();
        let takes = contents(folder);
        program(folder, "render", &["48", "56"]).unwrap();
        let drawn = contents(folder);
        // The example compresses its images on its own.
        let frame = Snapshot::load(&impact::path(folder, 48), CASE, 48).unwrap();
        let image = folder.join("library.png");
        let pair = impact::render(&frame, 640, 360, 4).unwrap();
        pair.beauty.save_png(&image).unwrap();
        assert!(fs::read(&image).unwrap() == fs::read(folder.join("beauty_0048.png")).unwrap());
        fs::remove_file(&image).unwrap();
        assert!(takes.iter().all(|take| drawn.contains(take)));
        let others: Vec<_> = drawn
            .iter()
            .map(|(name, _)| name.as_str())
            .filter(|name| !name.ends_with(".take"))
            .collect();
        assert_eq!(
            others,
            [
                "beauty_0048.png",
                "beauty_0056.png",
                "clay_0048.png",
                "clay_0056.png",
                "credits.txt",
                "qa_0048.json",
                "qa_0056.json"
            ]
        );

        type Link = fn(&Path, &Path) -> io::Result<()>;
        let links: &[(Link, &[&str])] = &[
            (|to, at| fs::hard_link(to, at), &["48"]),
            // Tick 56 is read before its file could be damaged, so only the bytes can tell.
            #[cfg(unix)]
            (|to, at| std::os::unix::fs::symlink(to, at), &["56", "48"]),
        ];
        for (link, ticks) in links {
            for (name, tick) in [
                ("beauty_0048.png", 56),
                ("clay_0048.png", 55),
                ("qa_0048.json", 54),
                ("credits.txt", 53),
            ] {
                fs::remove_file(folder.join(name)).unwrap();
                link(&impact::path(folder, tick), &folder.join(name)).unwrap();
            }
            program(folder, "render", ticks).unwrap();
            // Symlinks are not listed, so this also shows that files took their place.
            assert!(contents(folder) == drawn, "ticks {ticks:?}");
        }
    });
}

#[cfg(unix)]
#[test]
fn outputs_keep_their_permissions_and_protected_files_stay() {
    use std::os::unix::fs::{chown, MetadataExt, PermissionsExt};

    let set = |path: &Path, mode| {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    };
    let mode = |path: &Path| fs::metadata(path).unwrap().mode() & 0o7777;
    with_folder("modes", |folder| {
        program(folder, "bake", &[]).unwrap();
        // The usual umask gives none of the first three to a new file.
        let outputs = [
            ("beauty_0048.png", 0o600),
            ("clay_0048.png", 0o640),
            ("qa_0048.json", 0o666),
            ("credits.txt", 0o600),
        ]
        .map(|(name, mode)| (folder.join(name), mode));
        for (path, mode) in &outputs {
            fs::write(path, "old").unwrap();
            set(path, *mode);
        }
        program(folder, "render", &["48"]).unwrap();
        for (path, old) in &outputs {
            assert_ne!(fs::read(path).unwrap(), b"old", "{}", path.display());
            assert_eq!(mode(path), *old, "{}", path.display());
        }

        let beauty = &outputs[0].0;
        fs::write(beauty, "keep").unwrap();
        set(beauty, 0o400);
        let before = contents(folder);
        let error = program(folder, "render", &["48"]).unwrap_err().to_string();
        assert!(error.contains("write-protected"), "{error}");
        assert!(contents(folder) == before);
        assert_eq!(mode(beauty), 0o400);

        // The same for a snapshot, and for a file that only its group may write.
        let path = impact::path(folder, TICK);
        for protected in [0o400, 0o444, 0o460] {
            set(&path, protected);
            let error = sample().save(&path).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
            assert!(contents(folder) == before, "{protected:o}");
            assert_eq!(mode(&path), protected);
        }

        // Permission bits for a group are of no use without the group. This takes any other
        // group of this user.
        set(&path, 0o640);
        let output = std::process::Command::new("id").arg("-G").output().unwrap();
        let groups = String::from_utf8(output.stdout).unwrap();
        let usual = fs::metadata(&path).unwrap().gid();
        let group = groups
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .find(|&id| id != usual && chown(&path, None, Some(id)).is_ok());
        sample().save(&path).unwrap();
        assert!(fs::read(&path).unwrap() == sample().encode().unwrap());
        assert_eq!(fs::metadata(&path).unwrap().gid(), group.unwrap_or(usual));
        assert_eq!(mode(&path), 0o640);

        // A link lends neither its protection nor its permissions.
        let link = folder.join("link");
        std::os::unix::fs::symlink(beauty, &link).unwrap();
        take::publish(&link, b"new").unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_file());
        assert_eq!(fs::read(beauty).unwrap(), b"keep");
        assert_eq!(mode(beauty), 0o400);
    });
}
