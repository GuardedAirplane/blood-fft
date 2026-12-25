//! Timed reference for a normalized real forward and inverse pair.
use realfft::{num_complex::Complex, FftNum, RealFftPlanner};
use std::time::Instant;

fn measure<T: FftNum + Default + Into<f64>>(n: usize, count: usize, checksum: &mut f64) -> f64 {
    let mut planner = RealFftPlanner::<T>::new();
    let forward = planner.plan_fft_forward(n);
    let inverse = planner.plan_fft_inverse(n);
    let mut x = forward.make_input_vec();
    for (j, v) in x.iter_mut().enumerate() {
        *v = T::from_f64(((j * j + 53 * j + 13) % 251) as f64 / 128.0 - 1.0).unwrap();
    }
    let mut z = forward.make_output_vec();
    let mut scratch =
        vec![Complex::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
    let scale = T::from_f64(1.0 / n as f64).unwrap();
    let delta = T::from_f64(0.03125).unwrap();
    let mut sum = T::zero();
    let start = Instant::now();
    for k in 0..count {
        forward
            .process_with_scratch(&mut x, &mut z, &mut scratch)
            .unwrap();
        sum = sum + z[k % z.len()].re;
        inverse
            .process_with_scratch(&mut z, &mut x, &mut scratch)
            .unwrap();
        for value in &mut x {
            *value = *value * scale;
        }
        x[k % n] = x[k % n] + delta;
    }
    let elapsed = start.elapsed();
    *checksum = (sum + x[n / 2]).into();
    elapsed.as_nanos() as f64
}

#[no_mangle]
pub extern "C" fn trial_32(n: u32, count: u32, result: &mut f64, _len: usize) -> f64 {
    measure::<f32>(n as usize, count as usize, result)
}

#[no_mangle]
pub extern "C" fn trial_64(n: u32, count: u32, result: &mut f64, _len: usize) -> f64 {
    measure::<f64>(n as usize, count as usize, result)
}

mod suite;
