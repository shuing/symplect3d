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

/// Counts the launches that start outside the thread pool.
#[derive(Default)]
struct Outside(AtomicU32);

impl ComputeBackend for Outside {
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
        if rayon::current_thread_index().is_none() {
            self.0.fetch_add(1, Ordering::Relaxed);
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
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool.install(|| shower(&CpuRayonBackend, liquid));
            assert!(bits(&actual) == bits(&expected), "{threads} threads");
            assert_eq!(actual.state_hash(), expected.state_hash());
        }
    }
}

#[test]
fn substeps_launch_from_a_worker() {
    // From any other thread, each of these many small launches would wake up a worker and
    // wait for it. On a busy host that takes far longer than the work itself.
    let backend = Outside::default();
    shower(&backend, Liquid::WATER);
    let outside = backend.0.into_inner();
    assert!(outside <= 4, "{outside} launches from outside in 4 frames");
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
