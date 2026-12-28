//! The film solver must return the same bits for any backend, thread count and run.
use std::sync::atomic::{AtomicU32, Ordering};

use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::film::{Drains, Film, FilmStep, Liquid};
use symplect3d::glam::{Vec2, Vec3};

/// Implements only the required methods and inherits the serial kernel dispatch.
struct Serial;

impl ComputeBackend for Serial {
    fn capabilities(&self) -> BackendCapabilities {
        CpuRayonBackend.capabilities()
    }
    fn par_rows<T: Send, F: Fn(u32) -> T + Sync + Send>(&self, height: u32, row: F) -> Vec<T> {
        (0..height).map(row).collect()
    }
}

/// Counts the launches, and those of them that start outside the thread pool.
#[derive(Default)]
struct Launches {
    all: AtomicU32,
    outside: AtomicU32,
}

impl ComputeBackend for Launches {
    fn capabilities(&self) -> BackendCapabilities {
        CpuRayonBackend.capabilities()
    }
    fn par_rows<T: Send, F: Fn(u32) -> T + Sync + Send>(&self, height: u32, row: F) -> Vec<T> {
        CpuRayonBackend.par_rows(height, row)
    }
    fn try_for_each_mut<T, E, F>(&self, items: &mut [T], kernel: F) -> Result<(), E>
    where
        T: Send,
        E: Send,
        F: Fn(usize, &mut T) -> Result<(), E> + Sync + Send,
    {
        self.all.fetch_add(1, Ordering::Relaxed);
        if rayon::current_thread_index().is_none() {
            self.outside.fetch_add(1, Ordering::Relaxed);
        }
        CpuRayonBackend.try_for_each_mut(items, kernel)
    }
}

/// Showers a leaning, bumpy wall whose rows do not fill the last block.
fn shower(backend: &impl ComputeBackend, liquid: Liquid) -> Film {
    let drains = Drains {
        bottom: true,
        right: true,
        ..Drains::default()
    };
    let mut film = Film::new(liquid, 45, 61, 1.5e-3, drains).unwrap();
    // Polynomials avoid the trigonometry of the platform in the golden hash.
    let bump = |p: Vec2| (1.0 - (p - Vec2::new(0.02, 0.03)).length_squared() * 2e4).max(0.0);
    film.set_relief(|p| 1.5e-3 * bump(p) * bump(p)).unwrap();
    film.pour(|p| if p.x > p.y { 0.2e-3 } else { 0.0 }).unwrap();
    for frame in 0..4 {
        let nozzle = Vec2::new(0.012 + 0.005 * frame as f32, 0.052);
        let step = FilmStep {
            gravity: Vec3::new(1.0, -9.4, -2.0),
            ..FilmStep::default()
        };
        let jet = |p: Vec2| {
            if p.distance_squared(nozzle) < 16e-6 {
                0.02
            } else {
                0.0
            }
        };
        film.step_with(backend, step, jet).unwrap();
    }
    film
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// Raw bits of all visible state.
fn bits(film: &Film) -> Vec<u32> {
    let cells = (0..film.rows()).flat_map(|j| (0..film.columns()).map(move |i| (i, j)));
    cells
        .flat_map(|(i, j)| {
            let v = film.velocity(i, j);
            [film.thickness(i, j), v.x, v.y]
        })
        .map(f32::to_bits)
        .collect()
}

#[test]
fn films_match_bit_for_bit_across_backends_and_thread_counts() {
    for liquid in [Liquid::WATER, Liquid::SHAMPOO] {
        let expected = shower(&Serial, liquid);
        assert_eq!(bits(&expected).len(), 45 * 61 * 3);
        for threads in [1, 2, 4, 8, 11] {
            let actual = pool(threads).install(|| shower(&CpuRayonBackend, liquid));
            assert!(bits(&actual) == bits(&expected), "{threads} threads");
            assert_eq!(actual.state_hash(), expected.state_hash());
        }
    }
}

/// Splashes a poured film about on a bumpy patch for two steps. The case picks the liquid,
/// the drains and the way down.
fn splash(
    backend: &impl ComputeBackend,
    [columns, rows]: [usize; 2],
    dt: f32,
    case: usize,
) -> Film {
    let bit = |b: usize| (case >> b) & 1 == 1;
    let drains = Drains {
        left: bit(0),
        right: bit(1),
        bottom: bit(2),
        top: bit(3),
    };
    let liquid = [Liquid::WATER, Liquid::SHAMPOO, Liquid::SALIVA][case % 3];
    let gravity = [
        Vec3::new(0.0, -9.2, -3.4),
        Vec3::new(6.0, 5.0, -5.0),
        Vec3::new(-7.0, 1.0, 4.0),
    ][case / 3 % 3];
    let mut film = Film::new(liquid, columns, rows, 1e-3, drains).unwrap();
    film.set_relief(|p| 3e-4 * ((p.x * 310.0).fract() + (p.y * 170.0).fract()))
        .unwrap();
    film.pour(|p| 4e-4 * (1.0 + (p.x * 230.0).fract() - (p.y * 410.0).fract()))
        .unwrap();
    for _ in 0..2 {
        let rain = |p: Vec2| 0.01 * (p.x * 90.0 + p.y * 70.0).fract();
        film.step_with(backend, FilmStep { dt, gravity }, rain)
            .unwrap();
    }
    film
}

#[test]
fn films_of_any_shape_match_bit_for_bit_at_any_thread_count() {
    let pools = [1, 2, 3, 8, 11].map(pool);
    // From less than one block of rows to many blocks for every thread.
    let small = [[1, 1], [3, 2], [1, 40], [40, 1], [7, 9], [200, 3], [33, 34]];
    let large = [[96, 110], [150, 200], [1300, 9]];
    let grids = small.map(|grid| (grid, 1.0 / 60.0)).into_iter();
    for (case, (grid, dt)) in grids.chain(large.map(|grid| (grid, 2e-3))).enumerate() {
        let case = 5 * case + 1;
        let expected = splash(&Serial, grid, dt, case).state_hash();
        for pool in &pools {
            let actual = pool.install(|| splash(&CpuRayonBackend, grid, dt, case));
            let threads = pool.current_num_threads();
            assert_eq!(actual.state_hash(), expected, "{grid:?}, {threads} threads");
        }
    }
}

#[test]
fn launches_do_not_grow_with_the_substeps() {
    // Handing out work to other threads and waiting for them takes longer than a substep of
    // a small film. From outside the pool, a launch also has to wake up a worker.
    let backend = Launches::default();
    shower(&backend, Liquid::WATER);
    let (all, outside) = (backend.all.into_inner(), backend.outside.into_inner());
    assert!(outside <= 4, "{outside} launches from outside in 4 frames");
    assert!(all <= 12, "{all} launches in 4 frames");
}

#[test]
fn film_bits_never_change() {
    // An intended change of the solver may update these values. Say so in the changelog.
    let hashes = [Liquid::WATER, Liquid::SALIVA, Liquid::SHAMPOO]
        .map(|liquid| shower(&CpuRayonBackend, liquid).state_hash());
    let expected = [
        0xd9db_85b8_a244_7ab5,
        0x202e_a145_4ba8_5d69,
        0x681b_9fa0_e7ce_ed7a,
    ];
    assert_eq!(hashes, expected, "{hashes:#x?}");
}

#[test]
fn bits_of_tiny_films_never_change() {
    // Many of their rows have neighbours beyond both edges.
    let grids = (1..=9).flat_map(|rows| (1..=9).map(move |columns| [columns, rows]));
    let hash = grids.enumerate().fold(0_u64, |hash, (case, grid)| {
        let film = splash(&CpuRayonBackend, grid, 1.0 / 60.0, case);
        (hash.rotate_left(5) ^ film.state_hash()).wrapping_mul(0x100_0000_01b3)
    });
    assert_eq!(hash, 0x290d_2858_3706_5853, "{hash:#x}");
}

/// A small wet wall with grooves, a drain and a spray on its upper part.
fn wall(liquid: Liquid, drains: Drains) -> Film {
    let mut film = Film::new(liquid, 10, 16, 1.5e-3, drains).unwrap();
    film.set_relief(|p| 2e-5 * (p.x * 900.0 - (p.x * 900.0).floor()))
        .unwrap();
    film
}

fn shower_on(film: &mut Film, frames: u32) {
    let step = FilmStep {
        dt: 1.0 / 30.0,
        gravity: Vec3::new(1.0, -9.6, -0.5),
    };
    let spray = |p: Vec2| if p.y > 0.015 { 4e-4 } else { 0.0 };
    for _ in 0..frames {
        film.step_with(&CpuRayonBackend, step, spray).unwrap();
    }
}

fn load(from: &Film, mut to: Film) -> Film {
    let saved = from.state().map(<[f32]>::to_vec);
    to.set_state([&saved[0], &saved[1], &saved[2]]).unwrap();
    to
}

const EVERY_EDGE: Drains = Drains {
    left: true,
    right: true,
    bottom: true,
    top: true,
};

fn resumes_with_the_same_bits(liquid: Liquid) {
    for drains in [Drains::default(), EVERY_EDGE] {
        let mut running = wall(liquid, drains);
        shower_on(&mut running, 30);
        let mut loaded = load(&running, wall(liquid, drains));
        assert_eq!(loaded.state_hash(), running.state_hash());
        shower_on(&mut running, 300);
        // The running one uses the global pool; the loaded one a single thread.
        pool(1).install(|| shower_on(&mut loaded, 300));
        assert_eq!(loaded.state_hash(), running.state_hash());
    }
}

#[test]
fn a_saved_water_film_resumes_with_the_same_bits() {
    resumes_with_the_same_bits(Liquid::WATER);
}

#[test]
fn a_saved_shampoo_film_resumes_with_the_same_bits() {
    resumes_with_the_same_bits(Liquid::SHAMPOO);
}

#[test]
fn every_state_of_a_running_film_can_be_restored() {
    for drains in [Drains::default(), EVERY_EDGE] {
        let mut running = wall(Liquid::WATER, drains);
        running.pour(|p| 40.0 * p.x * p.y).unwrap();
        for frame in 0..60 {
            let sideways = if frame < 30 { 30.0 } else { -30.0 };
            let step = FilmStep {
                dt: 1.0 / 30.0,
                gravity: Vec3::new(sideways, -sideways, 0.0),
            };
            running.step_with(&CpuRayonBackend, step, |_| 0.0).unwrap();
            let loaded = load(&running, wall(Liquid::WATER, drains));
            assert_eq!(loaded.state_hash(), running.state_hash(), "frame {frame}");
        }
    }
}

#[test]
fn a_bad_film_state_is_rejected_and_changes_nothing() {
    let mut film = wall(Liquid::WATER, Drains::default());
    shower_on(&mut film, 30);
    let good = film.state().map(<[f32]>::to_vec);
    let before = film.state_hash();
    let mut reject = |state: &[Vec<f32>; 3]| {
        assert!(film.set_state([&state[0], &state[1], &state[2]]).is_err());
        assert_eq!(film.state_hash(), before);
    };
    // Ten columns and two cells of padding on either side.
    let stride = 14;
    let cell = 3 * stride + 5;
    for field in 0..3 {
        let mut short = good.clone();
        short[field].pop();
        reject(&short);
        let mut long = good.clone();
        long[field].push(0.0);
        reject(&long);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut state = good.clone();
            state[field][cell] = bad;
            reject(&state);
        }
    }
    let mut negative = good.clone();
    negative[0][cell] = -1e-6;
    reject(&negative);
    // Padding that differs from the edge, flow through each wall and a filled spare row.
    for (field, at) in [
        (0, 3 * stride),
        (0, 3 * stride + stride - 1),
        (1, 3 * stride + 2),
        (1, 3 * stride + 12),
        (1, 16 * stride + 5),
        (2, 5),
        (2, 16 * stride + 5),
        (2, 3 * stride),
    ] {
        let mut state = good.clone();
        state[field][at] += 0.01;
        reject(&state);
    }
    // A drain lets liquid out, never in.
    let mut open = wall(Liquid::WATER, EVERY_EDGE);
    for (field, at, inward) in [(2, 2, 0.01_f32), (2, 16 * stride + 2, -0.01)] {
        let mut state = open.state().map(<[f32]>::to_vec);
        state[field][at..at + 10].fill(inward);
        // Repeat the edge into the padding.
        state[field][at - 2..at].fill(inward);
        state[field][at + 10..at + 12].fill(inward);
        assert!(open.set_state([&state[0], &state[1], &state[2]]).is_err());
    }
    for (at, inward) in [(3 * stride, 0.01_f32), (3 * stride + 12, -0.01)] {
        let mut state = open.state().map(<[f32]>::to_vec);
        state[1][at..at + 2 + usize::from(at % stride == 0)].fill(inward);
        assert!(open.set_state([&state[0], &state[1], &state[2]]).is_err());
    }
}
