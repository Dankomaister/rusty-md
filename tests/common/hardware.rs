//! One device selection policy for library and integration tests.
use super::Backend;

/// A required device run fails before a test can silently filter a GPU out.
pub fn required_cuda() -> Option<Backend> {
    let list = std::env::var_os("RMD_CUDA_REQUIRED")?
        .into_string()
        .expect("invalid CUDA ordinals");
    let b = Backend::Cuda(list.parse().expect("invalid RMD_CUDA_REQUIRED list"));
    b.require_available()
        .expect("required CUDA configuration is unavailable");
    Some(b)
}

/// Only an optional CPU variant can be unavailable and skipped.
pub fn required_or_available(cpu: Backend) -> Option<Backend> {
    required_cuda().or_else(|| cpu.is_available().then_some(cpu))
}

/// Keep the same backend but run a control on one device.
pub fn single_device(backend: Backend) -> Backend {
    match backend {
        Backend::Cuda(devices) => Backend::cuda(&[devices.ordinals().next().unwrap()]).unwrap(),
        _ => backend,
    }
}

pub fn worker_counts(backend: Backend, counts: &[usize]) -> &[usize] {
    if matches!(backend, Backend::Cuda(_)) {
        &[1]
    } else {
        counts
    }
}

pub fn workers_for(backend: Backend, count: usize) -> usize {
    if matches!(backend, Backend::Cuda(_)) {
        1
    } else {
        count
    }
}

pub fn assert_active(backend: Backend, active: usize) {
    match backend {
        Backend::Cuda(devices) => assert_eq!(active, devices.ordinals().count()),
        _ => assert!(active > 1),
    }
}

pub fn backends() -> Vec<Backend> {
    if let Some(b) = required_cuda() {
        return vec![b];
    }
    [Backend::Portable, Backend::Avx512]
        .into_iter()
        .filter(|b| b.is_available())
        .collect()
}
