//! Whitewater and wet rock through the public interface.

use symplect3d::backend::CpuRayonBackend;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::{portable, Ray};
use symplect3d::sdf::{sd_box, SdfSample};
use symplect3d::shore::{
    Kind, Lifetimes, Particle, ShoreRegion, StepReport, WaterSample, Whitewater, WhitewaterConfig,
    WhitewaterState,
};

/// A boulder of 0.5 m, half under water.
fn boulder(p: Vec3) -> SdfSample {
    SdfSample::new(p.length() - 0.5, 1)
}

fn still(_: Vec2) -> WaterSample {
    WaterSample::still(0.0)
}

/// Water that runs along +x against the boulder.
fn surge(_: Vec2) -> WaterSample {
    WaterSample {
        height: 0.02,
        velocity: Vec3::new(2.5, 0.0, 0.0),
    }
}

/// Waves along +x that hit the boulder again and again.
fn waves(tick: u64) -> impl Fn(Vec2) -> WaterSample + Send + Sync {
    move |xz| {
        let phase = 4.0 * xz.x + 0.7 * xz.y - 6.0 * tick as f32 / 60.0;
        let (rise, run) = (portable::sin(phase), portable::cos(phase));
        WaterSample {
            height: 0.12 * rise,
            velocity: Vec3::new(0.6 + 1.6 * rise, -0.72 * run, 0.2 * rise),
        }
    }
}

fn config() -> WhitewaterConfig {
    WhitewaterConfig {
        seed: 0x5eed_0000_0042,
        lifetimes: Lifetimes {
            bubble: 1.0,
            foam: 1.5,
            spray: 1.0,
        },
        ..Default::default()
    }
}

/// Every bit of a state. Comparing floats would miss the sign of zero.
fn bits(state: &WhitewaterState) -> Vec<u64> {
    let mut all = vec![
        state.tick,
        state.next_id,
        state.rejected_count,
        state.expired_count,
        state.particles.len() as u64,
    ];
    for p in &state.particles {
        all.extend([p.id, u64::from(p.source), p.kind as u64, p.born, p.changed]);
        let [x, y, z] = p.position.to_array();
        let [u, v, w] = p.velocity.to_array();
        all.extend([x, y, z, u, v, w, p.radius, p.remaining].map(|f| u64::from(f.to_bits())));
    }
    all.extend(state.wetness.iter().map(|w| u64::from(w.to_bits())));
    all
}

fn check(water: &Whitewater) {
    let state = water.state();
    let live = state.particles.len();
    assert!(live <= water.config().max_particles);
    assert_eq!(state.next_id - state.expired_count, live as u64);
    assert!(state.particles.windows(2).all(|w| w[0].id < w[1].id));
    assert!(state.particles.iter().all(|p| p.id < state.next_id));
    assert!(state.wetness.iter().all(|w| (0.0..=1.0).contains(w)));
    let of_kinds: usize = Kind::ALL.map(|k| water.of_kind(k).count()).iter().sum();
    assert_eq!(of_kinds, live);
}

#[test]
fn still_water_sends_out_nothing() {
    let mut water = Whitewater::new(config(), boulder).unwrap();
    for _ in 0..120 {
        assert_eq!(water.step(still, boulder).unwrap(), StepReport::default());
    }
    let state = water.state();
    assert_eq!((state.tick, state.next_id), (120, 0));
    // The part under water is wet and the rest stays dry.
    for (site, &wet) in water.sites().iter().zip(&state.wetness) {
        assert_eq!(wet, if site.position.y <= 0.0 { 1.0 } else { 0.0 });
    }
}

#[test]
fn one_impulse_passes_through_the_states_and_ends() {
    let mut water = Whitewater::new(config(), boulder).unwrap();
    let start = water.step(surge, boulder).unwrap();
    assert!(start.emitted > 20, "{start:?}");
    // All start on the side that faces the current.
    assert!(water.state().particles.iter().all(|p| p.position.x < 0.05));

    let mut last: Vec<_> = water.state().particles.clone();
    let mut changes = [[0; 3]; 3];
    let (mut landed, mut highest) = (0, 0.0_f32);
    // The longest life is 1.5 s, so 90 ticks and one or two for rounding.
    for _ in 0..92 {
        let report = water.step(still, boulder).unwrap();
        assert_eq!((report.emitted, report.rejected), (0, 0));
        landed += report.landed;
        check(&water);
        for p in &water.state().particles {
            let old = last.iter().find(|old| old.id == p.id).unwrap();
            assert!(p.remaining < old.remaining);
            assert_eq!(p.changed == water.state().tick, p.kind != old.kind);
            changes[old.kind as usize][p.kind as usize] += 1;
            assert!(boulder(p.position).dist > -1e-3, "{p:?}");
            highest = highest.max(p.position.y);
        }
        last = water.state().particles.clone();
    }
    let changed = |from: Kind, to: Kind| changes[from as usize][to as usize];
    assert!(changed(Kind::Spray, Kind::Foam) + changed(Kind::Spray, Kind::Bubble) > 0);
    assert!(changed(Kind::Spray, Kind::Bubble) > 0, "{changes:?}");
    assert!(changed(Kind::Bubble, Kind::Foam) > 0, "{changes:?}");
    assert!(highest > 0.1, "{highest}");
    let state = water.state();
    assert!(state.particles.is_empty());
    assert_eq!(state.expired_count, start.emitted);
    assert!(landed <= start.emitted);
}

#[test]
fn rock_gets_wet_and_dries_steadily() {
    let config = config();
    let mut water = Whitewater::new(config, boulder).unwrap();
    // The side that is hit, just above the water.
    let front = Vec3::new(-0.495, 0.07, 0.0);
    let back = Vec3::new(0.495, 0.07, 0.0);
    assert_eq!(water.wetness(front), 0.0);
    let mut last = 0.0;
    for _ in 0..10 {
        water.step(surge, boulder).unwrap();
        check(&water);
        let wet = water.wetness(front);
        assert!(wet >= last && wet > 0.3, "{last} {wet}");
        last = wet;
    }
    assert!(water.wetness(back) < 0.1);

    // The water falls below the region, and after the last tracer nothing wets the rock.
    let away = |_: Vec2| WaterSample::still(-2.0);
    while !water.state().particles.is_empty() {
        water.step(away, boulder).unwrap();
    }
    let start = water.state().clone();
    assert!(start.wetness.iter().any(|&w| w > 0.9));
    for _ in 0..600 {
        let before = water.state().wetness.clone();
        water.step(away, boulder).unwrap();
        for (&old, &new) in before.iter().zip(&water.state().wetness) {
            assert!(new < old || (old == 0.0 && new == 0.0), "{old} {new}");
        }
    }
    // 10 s of a drying time of 20 s.
    let share = portable::exp(-0.5);
    for (&old, &new) in start.wetness.iter().zip(&water.state().wetness) {
        assert!((new - old * share).abs() < 2e-3, "{old} {new}");
    }
}

#[test]
fn drying_ends_at_zero() {
    let quick = WhitewaterConfig {
        dt: 0.1,
        dry_time: 1.0,
        ..config()
    };
    let mut water = Whitewater::new(quick, boulder).unwrap();
    water.step(surge, boulder).unwrap();
    assert!(water.state().wetness.contains(&1.0));
    // Wetness does not only approach zero: exp(-7) is less than 1 / 1024.
    for _ in 0..70 {
        water.step(|_| WaterSample::still(-2.0), boulder).unwrap();
    }
    assert!(water.state().wetness.iter().all(|w| w.to_bits() == 0));
}

#[test]
fn the_cap_holds_and_rejections_are_counted() {
    let free = config();
    let capped = WhitewaterConfig {
        max_particles: 25,
        ..free
    };
    // The first step sends out the same tracers, and the cap cuts the list.
    let mut all = Whitewater::new(free, boulder).unwrap();
    let mut few = Whitewater::new(capped, boulder).unwrap();
    let wanted = all.step(surge, boulder).unwrap().emitted;
    let report = few.step(surge, boulder).unwrap();
    assert!(wanted > 25);
    assert_eq!((report.emitted, report.rejected), (25, wanted - 25));
    assert_eq!(few.state().particles, all.state().particles[..25]);
    assert_eq!(few.state().wetness, all.state().wetness);

    let (mut emitted, mut rejected, mut expired) = (report.emitted, report.rejected, 0);
    let mut newest = 24;
    for tick in 0..240 {
        // The demand of the impacts does not depend on the cap.
        let wanted = all.step(waves(tick), boulder).unwrap();
        let report = few.step(waves(tick), boulder).unwrap();
        assert_eq!(wanted.rejected, 0);
        assert_eq!(report.emitted + report.rejected, wanted.emitted);
        emitted += report.emitted;
        rejected += report.rejected;
        expired += report.expired;
        check(&few);
        let state = few.state();
        assert_eq!(state.next_id, emitted);
        assert_eq!(state.rejected_count, rejected);
        assert_eq!(state.expired_count, expired);
        // Ids are new and have no gaps.
        let born = state.particles.iter().filter(|p| p.born == state.tick);
        for p in born {
            newest += 1;
            assert_eq!(p.id, newest);
        }
    }
    assert!(expired > 0 && rejected > 0);

    let none = WhitewaterConfig {
        max_particles: 0,
        ..free
    };
    let mut none = Whitewater::new(none, boulder).unwrap();
    assert_eq!(none.step(surge, boulder).unwrap().rejected, wanted);
    assert_eq!(none.state().next_id, 0);
}

#[test]
fn a_failed_step_changes_nothing() {
    let mut water = Whitewater::new(config(), boulder).unwrap();
    for tick in 0..40 {
        water.step(waves(tick), boulder).unwrap();
    }
    assert!(!water.state().particles.is_empty());
    let before = bits(water.state());
    let mut reference = water.clone();

    let sample = |height: f32, velocity: Vec3| WaterSample { height, velocity };
    for bad in [
        sample(f32::NAN, Vec3::ZERO),
        sample(f32::INFINITY, Vec3::ZERO),
        sample(1e7, Vec3::ZERO),
        sample(0.0, Vec3::new(0.0, f32::NAN, 0.0)),
        sample(0.0, Vec3::new(f32::NEG_INFINITY, 0.0, 0.0)),
    ] {
        assert!(water.step(|_| bad, boulder).is_err());
        assert_eq!(bits(water.state()), before);
        // One bad place is enough. The rest of the step is sound.
        let partly = |xz: Vec2| if xz.x > 0.3 { bad } else { surge(xz) };
        assert!(water.step(partly, boulder).is_err());
        assert_eq!(bits(water.state()), before);
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let hole = |_: Vec3| SdfSample::new(bad, 1);
        assert!(water.step(surge, hole).is_err());
        assert_eq!(bits(water.state()), before);
        assert!(Whitewater::new(config(), hole).is_err());
    }
    // Afterwards the run goes on as if nothing had happened.
    for tick in 40..60 {
        water.step(waves(tick), boulder).unwrap();
        reference.step(waves(tick), boulder).unwrap();
    }
    assert_eq!(bits(water.state()), bits(reference.state()));
}

#[test]
fn counters_do_not_wrap() {
    let mut water = Whitewater::new(config(), boulder).unwrap();
    water.step(still, boulder).unwrap();
    let full = |change: fn(&mut WhitewaterState)| {
        let mut state = water.state().clone();
        change(&mut state);
        Whitewater::restore(config(), boulder, state).unwrap()
    };
    let mut ids = full(|state| {
        state.next_id = u64::MAX - 3;
        state.expired_count = u64::MAX - 3;
    });
    let mut ticks = full(|state| state.tick = u64::MAX);
    // Nothing fits, so every impact adds to the count of rejections.
    let none = WhitewaterConfig {
        max_particles: 0,
        ..config()
    };
    let mut state = water.state().clone();
    state.rejected_count = u64::MAX - 3;
    let mut rejections = Whitewater::restore(none, boulder, state).unwrap();
    for water in [&mut ids, &mut ticks, &mut rejections] {
        let before = bits(water.state());
        assert!(water.step(surge, boulder).is_err());
        assert_eq!(bits(water.state()), before);
        // Without impacts only the tick can overflow.
        let last = water.state().tick == u64::MAX;
        assert_eq!(water.step(still, boulder).is_err(), last);
    }
}

/// A single tracer in a run that has just started.
fn alone(
    config: WhitewaterConfig,
    rock: impl Fn(Vec3) -> SdfSample + Send + Sync,
    kind: Kind,
    position: Vec3,
    velocity: Vec3,
) -> Result<Whitewater, &'static str> {
    let start = Whitewater::new(config, &rock)?;
    let mut state = start.state().clone();
    state.next_id = 1;
    state.particles.push(Particle {
        id: 0,
        source: start.sites()[0].cell,
        kind,
        born: 0,
        changed: 0,
        position,
        velocity,
        radius: 2e-3,
        remaining: 1.0,
    });
    Whitewater::restore(config, rock, state)
}

#[test]
fn foam_of_any_age_can_be_drawn() {
    let at = Vec3::new(-0.8, 0.0, 0.3);
    let xz = Vec2::new(at.x, at.z);
    let young = alone(config(), boulder, Kind::Foam, at, Vec3::ZERO).unwrap();
    let bump = |tick: u64| {
        let mut state = young.state().clone();
        state.tick = tick;
        let water = Whitewater::restore(config(), boulder, state).unwrap();
        water.frame().unwrap().foam_bump(xz)
    };
    // Foam has its full size after a tenth of a second and keeps it.
    let grown = bump(60);
    assert!(bump(0) > 0.0 && bump(0) < 0.5 * grown);
    for tick in [u64::MAX - 1, u64::MAX] {
        assert_eq!(bump(tick), grown);
    }
}

#[test]
fn rock_does_not_push_a_tracer_beyond_the_largest_speed() {
    // Sliding along the plane turns a part of the speed along x into speed along y.
    let slope = |p: Vec3| SdfSample::new(0.8 * p.x + 0.6 * p.y, 1);
    let config = WhitewaterConfig {
        dt: 1e-4,
        emission_rate: 0.0,
        ..config()
    };
    let start = Vec3::new(0.01, 0.0, 0.0);
    for (speed, accepted) in [(1e6, false), (8e5, true)] {
        let velocity = Vec3::new(-speed, speed, 0.0);
        let mut water = alone(config, slope, Kind::Foam, start, velocity).unwrap();
        let before = bits(water.state());
        let flow = |_: Vec2| WaterSample {
            height: 0.5,
            velocity,
        };
        assert_eq!(water.step(flow, slope).is_ok(), accepted, "{speed}");
        if accepted {
            let p = water.state().particles[0];
            assert!(p.kind == Kind::Bubble && p.velocity.y > speed, "{p:?}");
        } else {
            assert_eq!(bits(water.state()), before);
        }
        // Every state of a run can be restored.
        Whitewater::restore(config, slope, water.state().clone()).unwrap();
    }
}

#[test]
fn spray_that_leaves_the_region_does_not_land_beyond_it() {
    // The region ends at x = 1.6.
    let config = WhitewaterConfig {
        dt: 0.1,
        gravity: 0.0,
        spray_drag: 0.0,
        ..config()
    };
    let away = |_: Vec2| WaterSample::still(-2.0);
    for (wall, landed) in [(1.61, 0), (1.603, 0), (1.601, 1), (1.6, 1), (1.59, 1)] {
        let rock = move |p: Vec3| SdfSample::new(p.y.min(wall - p.x), 1);
        let start = Vec3::new(wall - 0.011, 0.04, 0.0);
        let velocity = Vec3::X * 10.0;
        let mut water = alone(config, rock, Kind::Spray, start, velocity).unwrap();
        let report = water.step(away, rock).unwrap();
        assert_eq!((report.expired, report.landed), (1, landed), "{wall}");
        let wet = water.state().wetness.iter().filter(|&&w| w > 0.0).count();
        assert_eq!(wet as u64, landed, "{wall}");
    }
}

#[test]
fn tracers_start_inside_the_region() {
    // The wall is so close to the end that the largest tracers have no room beside it.
    let unit = |cell: f32, cells: u32, radius: f32| WhitewaterConfig {
        region: ShoreRegion {
            origin: Vec3::ZERO,
            cell,
            cells: [cells; 3],
        },
        radius: [radius, radius],
        impact_band: 1.0,
        emission_rate: 1e4,
        ..config()
    };
    let flow = |_: Vec2| WaterSample {
        height: 0.5,
        velocity: Vec3::new(-3.0, 0.0, 0.0),
    };
    let wall = |p: Vec3| SdfSample::new(p.x - 0.98, 1);
    let mut water = Whitewater::new(unit(0.25, 4, 0.1), wall).unwrap();
    assert!(!water.sites().is_empty());
    let report = water.step(flow, wall).unwrap();
    assert_eq!(report, StepReport::default());
    // The rock still gets wet.
    assert!(water.state().wetness.iter().all(|&w| w > 0.9));

    // Here the middle of a site has room, but its edge reaches over the end of the region.
    let slope = |p: Vec3| SdfSample::new(0.6 * (p.x - 0.8) + 0.8 * (p.y - 0.5), 1);
    let config = unit(0.1, 10, 0.02);
    let mut water = Whitewater::new(config, slope).unwrap();
    let mut emitted = 0;
    for _ in 0..5 {
        emitted += water.step(flow, slope).unwrap().emitted;
        check(&water);
        for p in &water.state().particles {
            let inside = p.position.cmpge(Vec3::ZERO) & p.position.cmple(config.region.end());
            assert!(inside.all(), "{p:?}");
        }
        Whitewater::restore(config, slope, water.state().clone()).unwrap();
    }
    assert!(emitted > 500, "{emitted}");
}

#[test]
fn water_from_a_step_without_length_is_rejected() {
    for dt in [0.0, -0.0, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Also where the height does not change.
        for now in [0.0, 0.01] {
            let bad = WaterSample::from_motion(0.0, now, Vec2::new(0.1, 0.2), dt);
            assert_eq!(bad.height, now);
            assert!(!bad.velocity.is_finite(), "{dt} {now}");
            let mut water = Whitewater::new(config(), boulder).unwrap();
            assert!(water.step(|_| bad, boulder).is_err());
            assert_eq!(water.state().tick, 0);
        }
    }
}

/// 90 ticks of waves, then everything that a frame returns.
fn run(threads: usize) -> (Vec<u64>, Vec<u32>) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().unwrap().install(|| {
        let config = WhitewaterConfig {
            emission_rate: 6e4,
            max_particles: 6000,
            ..config()
        };
        let mut water = Whitewater::new_with(&CpuRayonBackend, config, boulder).unwrap();
        for tick in 0..90 {
            water.step(waves(tick), boulder).unwrap();
        }
        // Enough tracers for several parallel tasks, and a cap that was reached.
        assert!(water.state().particles.len() > 4096);
        assert!(water.state().rejected_count > 0);
        let frame = water.frame().unwrap();
        let queries = (0..2000).flat_map(|i| {
            let angle = i as f32 * 0.37;
            let xz =
                Vec2::new(portable::cos(angle), portable::sin(angle)) * (0.5 + 2e-4 * i as f32);
            let rock = Vec3::new(xz.x, 0.1, xz.y).normalize() * 0.5;
            [
                frame.foam_bump(xz),
                frame.foam_cover(xz),
                frame.wetness(rock),
            ]
            .map(f32::to_bits)
        });
        // Straight down on every drop, and on places where there may be none.
        let drops = frame.particles(Kind::Spray).iter().map(|p| p.position);
        let places = (0..500).map(|i| water.sites()[i].position);
        let hits = drops.chain(places).flat_map(|p| {
            let ray = Ray::new(Vec3::new(p.x, 2.0, p.z), Vec3::NEG_Y);
            match frame.spray_hit(&ray, 10.0, 7) {
                Some(hit) => {
                    let [x, y, z] = hit.position.to_array();
                    let [u, v, w] = hit.normal.to_array();
                    [hit.t, x, y, z, u, v, w].map(f32::to_bits)
                }
                None => [0; 7],
            }
        });
        let hits: Vec<_> = hits.collect();
        assert!(hits.iter().filter(|&&b| b != 0).count() > 1000);
        (bits(water.state()), queries.chain(hits).collect())
    })
}

#[test]
fn thread_count_does_not_change_a_bit() {
    let one = run(1);
    assert!(one.1.iter().any(|&b| b != 0));
    for threads in [2, 4] {
        assert!(run(threads) == one, "{threads} threads");
    }
    // The same on every platform.
    let hash = one.0.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ b).wrapping_mul(0x0100_0000_01b3)
    });
    assert_eq!(hash, 0x0060_1338_8320_4ad4, "{hash:#x}");
}

#[test]
fn a_restored_run_continues_with_the_same_bits() {
    let mut whole = Whitewater::new(config(), boulder).unwrap();
    for tick in 0..30 {
        whole.step(waves(tick), boulder).unwrap();
    }
    let saved = whole.state().clone();
    let mut rest = Whitewater::restore(config(), boulder, saved.clone()).unwrap();
    for tick in 30..70 {
        whole.step(waves(tick), boulder).unwrap();
        rest.step(waves(tick), boulder).unwrap();
    }
    assert_eq!(bits(whole.state()), bits(rest.state()));

    let broken: [fn(&mut WhitewaterState); 9] = [
        |s| s.next_id += 1,
        |s| s.expired_count = s.next_id + 1,
        |s| s.particles.swap(0, 1),
        |s| s.particles[0].position.x = f32::NAN,
        |s| s.particles[0].remaining = 0.0,
        |s| s.particles[0].changed = s.tick + 1,
        |s| s.particles[0].source = u32::MAX,
        |s| s.wetness[0] = 1.5,
        |s| s.wetness.truncate(1),
    ];
    for (i, change) in broken.iter().enumerate() {
        let mut state = saved.clone();
        change(&mut state);
        assert!(
            Whitewater::restore(config(), boulder, state).is_err(),
            "{i}"
        );
    }
}

#[test]
fn seeds_give_different_whitewater() {
    let run = |seed| {
        let config = WhitewaterConfig { seed, ..config() };
        let mut water = Whitewater::new(config, boulder).unwrap();
        water.step(surge, boulder).unwrap();
        bits(water.state())
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
    assert_ne!(run(1), run(1 | (1 << 32)));
}

#[test]
fn settings_out_of_range_are_rejected() {
    let bad: [fn(&mut WhitewaterConfig); 24] = [
        |c| c.dt = 0.0,
        |c| c.dt = f32::NAN,
        |c| c.max_particles = usize::MAX,
        |c| c.region.cell = 0.0,
        |c| c.region.cells = [0, 1, 1],
        |c| c.region.cells = [u32::MAX; 3],
        |c| c.region.cells = [1 << 17, 1, 1],
        |c| c.region.cells = [1 << 9; 3],
        |c| c.region.origin.x = 1e5,
        |c| c.region.origin.x = 2e6,
        |c| c.region.origin.y = f32::INFINITY,
        |c| c.gravity = -1.0,
        |c| c.wind.x = f32::NAN,
        |c| c.impact_threshold = 0.0,
        |c| c.impact_full = c.impact_threshold,
        |c| c.emission_rate = f32::INFINITY,
        |c| c.spray_drag = -0.1,
        |c| c.throw = f32::NAN,
        |c| c.surface_band = 0.0,
        |c| c.lifetimes.foam = f32::INFINITY,
        |c| c.radius = [4e-3, 1e-3],
        |c| c.radius = [1e-3, 0.03],
        |c| c.splash_wetting = 1.1,
        |c| c.dry_time = 0.0,
    ];
    assert!(Whitewater::new(config(), boulder).is_ok());
    for (i, change) in bad.iter().enumerate() {
        let mut config = config();
        change(&mut config);
        assert!(Whitewater::new(config, boulder).is_err(), "{i}");
    }
}

#[test]
fn flat_rock_on_the_border_of_cells_has_no_holes() {
    // Rounding puts the centers on both sides a little too far away at some of the heights.
    for step in 1..39 {
        let height = -0.8 + 0.05 * step as f32;
        let floor = |p: Vec3| SdfSample::new(p.y - height, 1);
        let water = Whitewater::new(config(), floor).unwrap();
        assert_eq!(water.sites().len(), 64 * 64, "{height}");
    }
}

#[test]
fn a_very_long_region_ends_its_search_for_rock() {
    // The longest way that a step can take: past a wall that is always close.
    let wall = |p: Vec3| SdfSample::new(p.y + 0.0103, 1);
    let config = WhitewaterConfig {
        dt: 0.1,
        region: ShoreRegion {
            origin: Vec3::new(-32.0, -0.012, -0.002),
            cell: 1e-3,
            cells: [1 << 16, 32, 4],
        },
        radius: [1e-4, 5e-4],
        gravity: 0.0,
        spray_drag: 0.0,
        emission_rate: 0.0,
        ..config()
    };
    let start = Whitewater::new(config, wall).unwrap();
    let mut state = start.state().clone();
    state.next_id = 1;
    state.particles.push(Particle {
        id: 0,
        source: start.sites()[0].cell,
        kind: Kind::Spray,
        born: 0,
        changed: 0,
        position: Vec3::new(-31.0, -0.0093, 0.0),
        velocity: Vec3::X * 9e5,
        radius: 5e-4,
        remaining: 1.0,
    });
    let mut water = Whitewater::restore(config, wall, state).unwrap();
    let report = water.step(|_| WaterSample::still(-2.0), wall).unwrap();
    assert_eq!((report.expired, report.landed), (1, 0));
}

#[test]
fn a_box_in_a_corner_of_the_region_works_too() {
    // Rock that leaves the region, flat faces and sharp edges.
    let pier = |p: Vec3| SdfSample::new(sd_box(p - Vec3::splat(0.4), Vec3::splat(0.4)), 2);
    let config = WhitewaterConfig {
        region: ShoreRegion {
            origin: Vec3::new(-0.6, -0.2, -0.2),
            cell: 0.04,
            cells: [30, 20, 20],
        },
        ..config()
    };
    let mut water = Whitewater::new(config, pier).unwrap();
    let mut seen = 0;
    for tick in 0..120 {
        seen += water.step(waves(tick), pier).unwrap().emitted;
        check(&water);
        for p in &water.state().particles {
            assert!(pier(p.position).dist > -1e-3, "{p:?}");
        }
    }
    assert!(seen > 100, "{seen}");
}
