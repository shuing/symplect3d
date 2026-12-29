//! The rock pool example: matched passes, the course of a wave in the diagnostic views and
//! equal output for any number of threads. The command line refuses options without an image
//! and destinations that are links or belong to someone else.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use symplect3d::glam::Vec3;
use symplect3d::math::Ray;
use symplect3d::render::{ImageBuffer, RenderConfig, Scene};
use symplect3d::shore::Kind;

#[path = "../examples/rock_pool.rs"]
#[allow(dead_code)]
mod rock_pool;

use rock_pool::{particle_view, publish, render_pair, wetness_view, Detail, RockPool, Save};
use rock_pool::{ROCK, SPRAY, STATES, WATER};

const FPS: u32 = 6;

fn config(frame: u32) -> RenderConfig {
    RenderConfig {
        width: 80,
        height: 45,
        frame,
        fps: FPS,
        samples: 1,
    }
}

fn count(view: &ImageBuffer, matches: impl Fn(&[u8]) -> bool) -> usize {
    view.rgb.chunks_exact(3).filter(|rgb| matches(rgb)).count()
}

/// Pixels of the particle view that show bubbles, foam and spray.
fn dots(view: &ImageBuffer) -> [usize; 3] {
    STATES.map(|(_, color)| count(view, |rgb| rgb == color))
}

/// What one frame leaves behind for a comparison with later ones.
struct Seen {
    tracers: [usize; 3],
    dots: [usize; 3],
    /// Tracers in the air or below the surface.
    before_foam: HashSet<u64>,
    foam: HashSet<u64>,
    /// Pixels of wet rock in the wetness view, and of all rock.
    wet: usize,
    rock: usize,
}

fn look(pool: &mut RockPool, frame: u32) -> Seen {
    let cfg = config(frame);
    let moment = pool.moment(frame).unwrap();
    let (pair, qa) = render_pair(&moment, cfg).unwrap();
    assert!(qa.pass, "frame {frame}: {qa:?}");
    assert_eq!(qa.geometry_parity_mismatch_px, 0);
    assert_eq!(qa.clay_max_chroma_diff, 0);
    let shows = |id| pair.geometry.iter().filter(|g| g.surface_id == id).count();
    assert!(shows(ROCK) > 0 && shows(WATER) > 0);

    // The views leave the pair as it is, and differ from it.
    let clay = pair.clay.rgb.clone();
    let particles = particle_view(&moment, cfg, &pair.clay);
    let wetness = wetness_view(&moment, cfg).unwrap();
    assert!(pair.clay.rgb == clay && particles.rgb != clay);

    let ids = |kind| moment.shore.particles(kind).iter().map(|p| p.id);
    Seen {
        tracers: Kind::ALL.map(|kind| moment.shore.particles(kind).len()),
        dots: dots(&particles),
        before_foam: ids(Kind::Bubble).chain(ids(Kind::Spray)).collect(),
        foam: ids(Kind::Foam).collect(),
        wet: count(&wetness, |rgb| rgb[2] > rgb[0]),
        rock: count(&wetness, |rgb| rgb[0] != rgb[2]),
    }
}

#[test]
fn a_wave_throws_spray_then_leaves_foam_and_wet_rock() {
    let mut pool = RockPool::new(Detail::COARSE, FPS).unwrap();
    // The impact, the surge through the pool and the retreat.
    let [impact, surge, retreat] = [1, 4, 8].map(|frame| look(&mut pool, frame));
    for seen in [&impact, &surge] {
        assert!(seen.dots.iter().all(|&n| n > 0), "dots {:?}", seen.dots);
    }
    let [_, foam, spray] = [0, 1, 2].map(|kind| {
        let of = |seen: &Seen| (seen.tracers[kind], seen.dots[kind]);
        [of(&impact), of(&surge), of(&retreat)]
    });
    // Spray falls back, while foam gathers.
    assert!(spray[0].0 > spray[1].0 && spray[1].0 > 4 * spray[2].0);
    assert!(spray[0].1 > 4 * spray[2].1);
    assert!(foam[2].0 > 2 * foam[0].0 && foam[2].1 > foam[0].1);
    // The foam of the retreat was spray or bubbles before.
    assert!(retreat.foam.intersection(&surge.before_foam).count() > 20);
    assert!(surge.foam.intersection(&impact.before_foam).count() > 20);
    // The wave wets rock that was dry, but not all of it.
    assert!(
        retreat.wet as f32 > 1.15 * impact.wet as f32,
        "wet pixels: {} at the impact, {} after it",
        impact.wet,
        retreat.wet
    );
    assert!(impact.wet > 0 && retreat.wet < retreat.rock);
}

#[test]
fn drops_and_foam_relief_are_shared_geometry() {
    // Fine enough for the relief of the foam.
    let detail = Detail {
        water: 0.02,
        ..Detail::COARSE
    };
    let mut pool = RockPool::new(detail, FPS).unwrap();
    let moment = pool.moment(3).unwrap();
    // Every ray that both passes share meets a drop unless something nearer hides it.
    let eye = moment.camera(0.0).position;
    let drops = moment.shore.particles(Kind::Spray);
    let mut met = 0;
    for drop in drops {
        let to = drop.position - eye;
        let hit = moment.first_hit(&Ray::new(eye, to.normalize())).unwrap();
        assert!(hit.t <= to.length(), "a drop lets a ray pass");
        met += usize::from(hit.surface_id == SPRAY);
    }
    assert!(4 * met > drops.len(), "{met} of {} drops", drops.len());

    // The surface lies higher where foam floats than the water the tracers follow.
    let (mut lift, mut rafts) = (0.0, 0);
    for foam in moment.shore.particles(Kind::Foam) {
        let above = foam.position + 0.3 * Vec3::Y;
        let down = moment.first_hit(&Ray::new(above, -Vec3::Y));
        if let Some(hit) = down.filter(|hit| hit.surface_id == WATER) {
            lift += hit.position.y - foam.position.y;
            rafts += 1;
        }
    }
    assert!(rafts > 50);
    let lift = lift / rafts as f32;
    assert!(lift > 3e-4, "foam lifts the water by {lift} m");
}

#[test]
fn threads_do_not_change_a_byte() {
    let run = |threads: usize| {
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        workers.install(|| {
            let mut pool = RockPool::new(Detail::COARSE, FPS).unwrap();
            let cfg = config(1);
            let moment = pool.moment(1).unwrap();
            let (pair, _) = render_pair(&moment, cfg).unwrap();
            let views = [
                particle_view(&moment, cfg, &pair.clay).rgb,
                wetness_view(&moment, cfg).unwrap().rgb,
            ];
            let wetness = moment.shore.sites().1.iter().map(|w| w.to_bits());
            (
                pair.geometry_hash,
                pair.beauty.rgb,
                pair.clay.rgb,
                views,
                wetness.collect::<Vec<_>>(),
            )
        })
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one.0, four.0, "geometry");
    assert!(one.1 == four.1, "Beauty");
    assert!(one.2 == four.2, "Clay");
    assert!(one.3 == four.3, "diagnostic views");
    assert!(one.4 == four.4, "wetness");
}

#[test]
fn frames_must_ascend_and_divide_the_steps() {
    assert!(RockPool::new(Detail::COARSE, 0).is_err());
    assert!(RockPool::new(Detail::COARSE, 7).is_err());
    let mut pool = RockPool::new(Detail::COARSE, 60).unwrap();
    assert!(pool.moment(1).is_ok());
    assert!(pool.moment(0).is_err());
}

#[test]
fn details_that_no_grid_can_hold_are_refused() {
    type Field = fn(&mut Detail) -> &mut f32;
    let cells: [Field; 4] = [
        |d| &mut d.water,
        |d| &mut d.land,
        |d| &mut d.light,
        |d| &mut d.shore,
    ];
    for cell in cells {
        for size in [0.0, -0.1, 1e-6, 2.0, f32::INFINITY, f32::NAN] {
            let mut detail = Detail::COARSE;
            *cell(&mut detail) = size;
            assert!(RockPool::new(detail, FPS).is_err(), "{detail:?}");
        }
    }
    // The coarsest cells still make a picture.
    let mut detail = Detail::COARSE;
    for cell in cells {
        *cell(&mut detail) = 0.5;
    }
    let mut pool = RockPool::new(detail, FPS).unwrap();
    render_pair(&pool.moment(0).unwrap(), config(0)).unwrap();
}

#[test]
fn the_flat_sea_is_never_behind_a_ray() {
    let mut pool = RockPool::new(Detail::COARSE, FPS).unwrap();
    let moment = pool.moment(0).unwrap();
    // Beyond the maps, where only the flat sea is left.
    let down = |y| moment.first_hit(&Ray::new(Vec3::new(100.0, y, 50.0), -Vec3::Y));
    assert_eq!(
        down(2.0).map(|hit| (hit.t, hit.surface_id)),
        Some((2.0, WATER))
    );
    assert!(down(-1.0).is_none());
}

// ---------------------------------------------------------------------------------------
// Command line

/// An empty directory that is removed with its contents.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("rock-pool-{}-{id}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    /// Runs the command line into `pool` in this directory and returns its error.
    fn run(&self, line: &str) -> Result<(), String> {
        let out = self.0.join("pool").to_str().unwrap().to_owned();
        let args = line.split_whitespace().map(str::to_owned);
        let args = args.chain(["--out".to_owned(), out]);
        rock_pool::run(args, Detail::COARSE).map_err(|e| e.to_string())
    }

    /// Names and contents of the files in `pool`. A link without a target has none.
    fn files(&self) -> BTreeMap<String, Option<Vec<u8>>> {
        let entries = fs::read_dir(self.0.join("pool"))
            .unwrap()
            .map(Result::unwrap);
        entries
            .map(|e| {
                (
                    e.file_name().into_string().unwrap(),
                    fs::read(e.path()).ok(),
                )
            })
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn numbers_without_an_image_are_refused() {
    let dir = Scratch::new();
    for (line, named) in [
        ("--frames 0", "--frames"),
        ("--width 0", "--width"),
        ("--height 0", "--height"),
        ("--samples 0", "--samples"),
        ("--fps 0", "--fps"),
        ("--fps 7", "--fps"),
        ("--frames 0 --width 0", "--width"),
        ("--frames 65537", "--frames"),
        ("--width 40000", "32768"),
        ("--samples 16777217", "samples"),
        ("--start 4294967295", "--start"),
        ("--start 2147483647 --fps 30", "--start"),
        ("--width -1", "--width"),
        ("--depth 3", "--depth"),
    ] {
        let error = dir.run(line).expect_err(line);
        assert!(error.contains(named), "{line}: {error}");
        assert!(!dir.0.join("pool").exists(), "{line} left a directory");
    }
}

#[test]
fn a_run_replaces_old_files_and_leaves_no_others() {
    let dir = Scratch::new();
    fs::create_dir(dir.0.join("pool")).unwrap();
    for name in ["beauty_0001.png", "qa_0002.json", "notes.txt"] {
        fs::write(dir.0.join("pool").join(name), b"old").unwrap();
    }
    dir.run("--width 40 --height 24 --samples 1 --fps 6 --start 1 --frames 2 --diagnostics")
        .unwrap();
    let mut files = dir.files();
    assert_eq!(files.remove("notes.txt"), Some(Some(b"old".to_vec())));
    assert_eq!(files.len(), 10, "{:?}", files.keys());
    for frame in ["0001", "0002"] {
        let mut take = |name: String| files.remove(&name).unwrap().unwrap();
        let images = ["beauty", "clay", "particles", "wetness"];
        let images = images.map(|name| take(format!("{name}_{frame}.png")));
        assert!(images.iter().all(|png| png.starts_with(b"\x89PNG")));
        assert_eq!(images.iter().collect::<HashSet<_>>().len(), 4);
        let report = String::from_utf8(take(format!("qa_{frame}.json"))).unwrap();
        assert!(report.contains("\"pass\": true"), "{report}");
    }
}

#[test]
fn a_failed_write_keeps_the_old_files() {
    let dir = Scratch::new();
    let pool = dir.0.join("pool");
    fs::create_dir(&pool).unwrap();
    fs::write(pool.join("a"), b"old").unwrap();
    let files: [(PathBuf, Save<'_>); 2] = [
        (pool.join("a"), Box::new(|writer| writer.write_all(b"new"))),
        (
            pool.join("b"),
            Box::new(|writer| {
                writer.write_all(b"half")?;
                Err(io::Error::other("the disk is full"))
            }),
        ),
    ];
    assert!(publish(&files).is_err());
    let old = BTreeMap::from([("a".to_owned(), Some(b"old".to_vec()))]);
    assert_eq!(dir.files(), old);
}

#[cfg(unix)]
#[test]
fn links_in_place_of_outputs_are_refused_before_rendering() {
    use std::os::unix::fs::symlink;
    let line = "--width 40 --height 24 --samples 1 --fps 6 --start 8 --frames 2 --diagnostics";
    // From one output to another that exists or not, in a later frame, and to a file elsewhere.
    for (link, target, exists) in [
        ("wetness_0008.png", "beauty_0008.png", true),
        ("wetness_0008.png", "beauty_0008.png", false),
        ("beauty_0008.png", "clay_0008.png", true),
        ("qa_0009.json", "beauty_0008.png", true),
        ("particles_0009.png", "../elsewhere.png", true),
    ] {
        for hard in [false, true] {
            if hard && !exists {
                continue;
            }
            let dir = Scratch::new();
            let pool = dir.0.join("pool");
            fs::create_dir(&pool).unwrap();
            if exists {
                fs::write(pool.join(target), b"old").unwrap();
            }
            if hard {
                fs::hard_link(pool.join(target), pool.join(link)).unwrap();
            } else {
                symlink(target, pool.join(link)).unwrap();
            }
            let before = dir.files();
            let error = dir.run(line).expect_err(link);
            assert!(error.contains("link"), "{error}");
            // A hard link has two equal names, and either can be the one that is refused.
            assert!(hard || error.contains(link), "{error}");
            assert!(dir.files() == before, "{link} to {target} changed a file");
            if exists {
                assert_eq!(fs::read(pool.join(target)).unwrap(), b"old");
            }
        }
    }
}

/// A link can take the place of an output while a frame renders.
#[cfg(unix)]
#[test]
fn a_link_that_appears_late_is_not_followed() {
    let dir = Scratch::new();
    let pool = dir.0.join("pool");
    fs::create_dir(&pool).unwrap();
    let (first, second) = (pool.join("a"), pool.join("b"));
    let files: [(PathBuf, Save<'_>); 2] = [
        (first.clone(), Box::new(|writer| writer.write_all(b"first"))),
        (
            second.clone(),
            Box::new(|writer| {
                std::os::unix::fs::symlink(&first, &second)?;
                writer.write_all(b"second")
            }),
        ),
    ];
    fs::write(&first, b"old").unwrap();
    assert!(publish(&files).is_err());
    assert_eq!(fs::read(&first).unwrap(), b"old");
    assert_eq!(dir.files().len(), 2, "a temporary file is left");
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::os::unix::fs::{chown, symlink, MetadataExt, PermissionsExt};
    use std::path::Path;

    /// All twelve permission bits.
    fn mode(path: &Path) -> u32 {
        fs::symlink_metadata(path).unwrap().mode() & 0o7777
    }

    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(self::mode(path), mode);
    }

    /// The directory `pool` with one file in it.
    fn old_file(dir: &Scratch, name: &str) -> PathBuf {
        let pool = dir.0.join("pool");
        fs::create_dir(&pool).unwrap();
        fs::write(pool.join(name), b"old").unwrap();
        pool.join(name)
    }

    /// The temporary files in `pool`.
    fn parts(pool: &Path) -> Vec<PathBuf> {
        let entries = fs::read_dir(pool).unwrap().map(|e| e.unwrap().path());
        entries
            .filter(|p| p.extension().is_some_and(|e| e == "part"))
            .collect()
    }

    fn replace(path: &Path) -> io::Result<()> {
        let save: Save<'_> = Box::new(|writer| writer.write_all(b"new"));
        publish(&[(path.to_owned(), save)])
    }

    #[test]
    fn nobody_else_can_open_a_file_before_it_is_complete() {
        let dir = Scratch::new();
        let secret = old_file(&dir, "secret");
        let pool = dir.0.join("pool");
        set_mode(&secret, 0o600);
        fs::write(pool.join("shared"), b"old").unwrap();
        set_mode(&pool.join("shared"), 0o664);
        let seen = AtomicU32::new(0);
        let files = ["secret", "shared", "fresh"].map(|name| {
            let save: Save<'_> = Box::new(|writer| {
                writer.write_all(b"new")?;
                for part in parts(&pool) {
                    assert_eq!(mode(&part), 0o600, "{}", part.display());
                    seen.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            });
            (pool.join(name), save)
        });
        publish(&files).unwrap();
        // One part for the first file, two for the second and three for the last.
        assert_eq!(seen.load(Ordering::Relaxed), 6);
        assert!(dir.files().values().all(|f| f.as_deref() == Some(b"new")));
        // Replaced files keep their permissions, and new ones get the usual ones.
        assert_eq!(mode(&secret), 0o600);
        assert_eq!(mode(&pool.join("shared")), 0o664);
        fs::write(pool.join("usual"), b"").unwrap();
        assert_eq!(mode(&pool.join("fresh")), mode(&pool.join("usual")));
    }

    #[test]
    fn special_permission_bits_are_not_copied() {
        let dir = Scratch::new();
        let file = old_file(&dir, "file");
        for special in [0o4000, 0o2000, 0o1000] {
            let bits = fs::Permissions::from_mode(special | 0o755);
            let set = fs::set_permissions(&file, bits).is_ok() && mode(&file) & special != 0;
            // A system may keep the others from ordinary users.
            assert!(set || special != 0o4000);
            if !set {
                eprintln!("skipped: {special:o} cannot be set");
                continue;
            }
            replace(&file).unwrap();
            assert_eq!(mode(&file), 0o755);
            assert_eq!(fs::read(&file).unwrap(), b"new");
        }
    }

    #[test]
    fn files_that_this_process_cannot_write_are_refused() {
        let line = "--width 40 --height 24 --samples 1 --fps 6";
        // Nobody may write the first file. Only the group may write the second, but the
        // permissions of the owner come first.
        for bits in [0o444, 0o460] {
            let dir = Scratch::new();
            let file = old_file(&dir, "clay_0008.png");
            set_mode(&file, bits);
            if bits == 0o460 && fs::OpenOptions::new().write(true).open(&file).is_ok() {
                // The superuser may write any file.
                continue;
            }
            for error in [
                dir.run(line).unwrap_err(),
                replace(&file).unwrap_err().to_string(),
            ] {
                assert!(error.contains("clay_0008.png"), "{error}");
            }
            assert_eq!(mode(&file), bits);
            let old = BTreeMap::from([("clay_0008.png".to_owned(), Some(b"old".to_vec()))]);
            assert_eq!(dir.files(), old);
        }
    }

    #[test]
    fn files_of_another_group_are_refused() {
        let dir = Scratch::new();
        let file = old_file(&dir, "clay_0008.png");
        let usual = fs::metadata(&file).unwrap().gid();
        // The other groups of this user, and one that only the superuser can choose.
        let output = std::process::Command::new("id").arg("-G").output().unwrap();
        let groups = String::from_utf8(output.stdout).unwrap() + " 1";
        let Some(group) = groups
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .find(|&id| id != usual && chown(&file, None, Some(id)).is_ok())
        else {
            eprintln!("skipped: this user has only one group");
            return;
        };
        for error in [
            dir.run("--width 40 --height 24 --samples 1 --fps 6")
                .unwrap_err(),
            replace(&file).unwrap_err().to_string(),
        ] {
            assert!(error.contains("group"), "{error}");
        }
        assert_eq!(fs::metadata(&file).unwrap().gid(), group);
        let old = BTreeMap::from([("clay_0008.png".to_owned(), Some(b"old".to_vec()))]);
        assert_eq!(dir.files(), old);
    }

    /// Someone who can write the directory swaps a temporary file for a link.
    #[test]
    fn a_link_in_place_of_a_temporary_file_is_not_followed() {
        let dir = Scratch::new();
        let file = old_file(&dir, "file");
        let pool = dir.0.join("pool");
        let victim = dir.0.join("victim");
        fs::write(&victim, b"victim").unwrap();
        set_mode(&victim, 0o640);
        set_mode(&file, 0o666);
        let save: Save<'_> = Box::new(|writer| {
            let [part] = &parts(&pool)[..] else {
                panic!("one temporary file");
            };
            fs::remove_file(part)?;
            symlink(&victim, part)?;
            writer.write_all(b"new")
        });
        let error = publish(&[(file.clone(), save)]).unwrap_err().to_string();
        assert!(error.contains("took the place"), "{error}");
        assert_eq!(fs::read(&victim).unwrap(), b"victim");
        assert_eq!(mode(&victim), 0o640);
        let old = BTreeMap::from([("file".to_owned(), Some(b"old".to_vec()))]);
        assert_eq!(dir.files(), old);
    }
}
