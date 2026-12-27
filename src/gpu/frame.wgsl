// src/gpu.rs puts this frame in front of every kernel. The kernel defines
// `fn kernel(item: u32)`, which runs once per item and pass in no fixed order.

@group(0) @binding(0) var<storage, read> launch: array<u32>;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> failures: array<atomic<u32>>;

// Word k of the parameters of this pass.
fn param(k: u32) -> u32 {
    return launch[k + 2u];
}

fn param3(k: u32) -> vec3<u32> {
    return vec3(param(k), param(k + 1u), param(k + 2u));
}

fn load3(k: u32) -> vec3<u32> {
    return vec3(data[k], data[k + 1u], data[k + 2u]);
}

fn store3(k: u32, v: vec3<u32>) {
    data[k] = v.x;
    data[k + 1u] = v.y;
    data[k + 2u] = v.z;
}

// Rejects the whole launch. The host reports the lowest item of the first bad pass.
fn fail(item: u32) {
    atomicMin(&failures[launch[0]], item);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
    let item = (group.y * grid.x + group.x) * 64u + local;
    if item < launch[1] {
        kernel(item);
    }
}
