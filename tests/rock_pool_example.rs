//! The rock pool example: matched passes, the course of a wave in the diagnostic views and
//! equal output for any number of threads.

use std::collections::HashSet;

use symplect3d::glam::Vec3;
use symplect3d::math::Ray;
use symplect3d::render::{ImageBuffer, RenderConfig, Scene};
use symplect3d::shore::Kind;

#[path = "../examples/rock_pool.rs"]
#[allow(dead_code)]
mod rock_pool;

use rock_pool::{particle_view, render_pair, wetness_view, Detail, RockPool};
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
