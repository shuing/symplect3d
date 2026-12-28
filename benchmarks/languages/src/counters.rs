//! Processor time and, on macOS, instructions and cycles of this process.

use std::ops::{Div, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub seconds: f64,
    pub instructions: f64,
    /// Instructions and cycles on the performance cores alone
    pub fast_instructions: f64,
    pub fast_cycles: f64,
}

impl Sub for Counters {
    type Output = Self;

    fn sub(self, before: Self) -> Self {
        Self {
            seconds: self.seconds - before.seconds,
            instructions: self.instructions - before.instructions,
            fast_instructions: self.fast_instructions - before.fast_instructions,
            fast_cycles: self.fast_cycles - before.fast_cycles,
        }
    }
}

impl Div<f64> for Counters {
    type Output = Self;

    fn div(self, count: f64) -> Self {
        Self {
            seconds: self.seconds / count,
            instructions: self.instructions / count,
            fast_instructions: self.fast_instructions / count,
            fast_cycles: self.fast_cycles / count,
        }
    }
}

/// A name and how to get the number.
pub type Measure = (&'static str, fn(&Counters) -> f64);

#[cfg(target_os = "macos")]
mod system {
    use super::{Counters, Measure};

    /// What is known here. The first measure is the one to compare.
    pub const MEASURES: [Measure; 3] = [
        ("cycles", cycles),
        ("instructions", |cost| cost.instructions),
        ("ns", |cost| cost.seconds * 1e9),
    ];

    /// The cycles that all instructions would take on the performance cores.
    fn cycles(cost: &Counters) -> f64 {
        cost.instructions * cost.fast_cycles / cost.fast_instructions
    }

    extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, usage: *mut [u64; 58]) -> i32;
        fn mach_timebase_info(fraction: *mut [u32; 2]) -> i32;
        fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
    }

    /// Asks for the performance cores.
    pub fn prepare() {
        const USER_INTERACTIVE: u32 = 0x21;
        // SAFETY: Changes only how this thread is scheduled.
        unsafe { pthread_set_qos_class_self_np(USER_INTERACTIVE, 0) };
    }

    pub fn read() -> Counters {
        const VERSION: i32 = 6;
        let (mut usage, mut ticks) = ([0; 58], [0; 2]);
        // SAFETY: `rusage_info_v6` consists of 16 bytes and 56 numbers of 64 bits.
        let code = unsafe {
            mach_timebase_info(&mut ticks);
            proc_pid_rusage(getpid(), VERSION, &mut usage)
        };
        assert_eq!(code, 0, "this version of macOS has no rusage_info_v6");
        let field = |index: usize| usage[2 + index] as f64;
        let [numerator, denominator] = ticks.map(f64::from);
        Counters {
            seconds: (field(0) + field(1)) * numerator / denominator * 1e-9,
            instructions: field(29),
            fast_instructions: field(38),
            fast_cycles: field(39),
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod system {
    use super::{Counters, Measure};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const MEASURES: [Measure; 1] = [("ns", |cost| cost.seconds * 1e9)];

    pub fn prepare() {}

    /// Elapsed instead of processor time.
    pub fn read() -> Counters {
        static START: OnceLock<Instant> = OnceLock::new();
        Counters {
            seconds: START.get_or_init(Instant::now).elapsed().as_secs_f64(),
            ..Counters::default()
        }
    }
}

pub use system::{prepare, read, MEASURES};
