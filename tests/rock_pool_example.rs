//! The rock pool example: matched passes, the course of a wave in the diagnostic views and
//! equal output for any number of threads. The command line refuses options without an image
//! and destinations that are links.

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
        (pool.join("a"), Box::new(|path| fs::write(path, b"new"))),
        (
            pool.join("b"),
            Box::new(|path| {
                fs::write(path, b"half")?;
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
        (first.clone(), Box::new(|path| fs::write(path, b"first"))),
        (
            second.clone(),
            Box::new(|path| {
                std::os::unix::fs::symlink(&first, &second)?;
                fs::write(path, b"second")
            }),
        ),
    ];
    fs::write(&first, b"old").unwrap();
    assert!(publish(&files).is_err());
    assert_eq!(fs::read(&first).unwrap(), b"old");
    assert_eq!(dir.files().len(), 2, "a temporary file is left");
}
