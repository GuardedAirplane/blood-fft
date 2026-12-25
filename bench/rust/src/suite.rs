//! Input-preserving RealFFT adapter for bench/suite. Keep trial_32/64 intact.
use realfft::{num_complex::Complex, FftNum, RealFftPlanner};
use std::{slice, time::Instant};

struct Trial<'a, T> {
    cfg: &'a [u64],
    input: &'a [T],
    spectrum: &'a [Complex<T>],
    forward: &'a mut [Complex<T>],
    inverse: &'a mut [T],
    pair: &'a mut [T],
    pressure: &'a mut [u64],
    times: &'a mut [u64],
}

fn run<T: FftNum + Default>(trial: Trial<T>) -> Result<(), realfft::FftError> {
    let n = *trial.cfg.last().unwrap() as usize;
    let m = n / 2 + 1;
    let start = Instant::now();
    let mut planner = RealFftPlanner::<T>::new();
    let f = planner.plan_fft_forward(n);
    let b = planner.plan_fft_inverse(n);
    let mut samples = f.make_input_vec();
    let mut bins = f.make_output_vec();
    let mut scratch = vec![Complex::default(); f.get_scratch_len().max(b.get_scratch_len())];
    let scale = T::from_f64(1.0 / n as f64).unwrap();
    trial.times[0] = start.elapsed().as_nanos() as u64;

    // RealFFT can overwrite both kinds of input. Reuse a row copy.
    let mut forward =
        |output: &mut [Complex<T>], scratch: &mut [Complex<T>]| -> Result<(), realfft::FftError> {
            for (x, z) in trial.input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
                samples.copy_from_slice(x);
                f.process_with_scratch(&mut samples, z, scratch)?;
            }
            Ok(())
        };
    let mut inverse = |source: &[Complex<T>],
                       output: &mut [T],
                       scratch: &mut [Complex<T>]|
     -> Result<(), realfft::FftError> {
        for (z, x) in source.chunks_exact(m).zip(output.chunks_exact_mut(n)) {
            bins.copy_from_slice(z);
            b.process_with_scratch(&mut bins, x, scratch)?;
            for sample in x {
                *sample = *sample * scale;
            }
        }
        Ok(())
    };
    for (k, ns) in trial.times.iter_mut().enumerate().skip(1) {
        if k >= 6 + trial.cfg[1] as usize {
            for line in trial.pressure.iter_mut().step_by(8) {
                *line += 1;
            }
        }
        let count = if (3..=5).contains(&k) {
            trial.cfg[0]
        } else {
            1
        };
        let start = Instant::now();
        for _ in 0..count {
            match k {
                1 | 3 => forward(trial.forward, &mut scratch)?,
                2 | 4 => inverse(trial.spectrum, trial.inverse, &mut scratch)?,
                _ => {
                    forward(trial.forward, &mut scratch)?;
                    inverse(trial.forward, trial.pair, &mut scratch)?;
                }
            }
        }
        *ns = start.elapsed().as_nanos() as u64;
    }
    Ok(())
}

macro_rules! export {
    ($name:ident, $t:ty) => {
        /// # Safety
        /// The suite supplies eight live, aligned, disjoint buffers. Lengths
        /// count scalar elements, including both halves of each complex bin.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            cfg: *const u64,
            nc: usize,
            x: *const $t,
            nx: usize,
            z: *const Complex<$t>,
            nz: usize,
            f: *mut Complex<$t>,
            nf: usize,
            y: *mut $t,
            ny: usize,
            pair: *mut $t,
            np: usize,
            pressure: *mut u64,
            words: usize,
            times: *mut u64,
            nt: usize,
        ) -> u32 {
            let trial = Trial {
                cfg: slice::from_raw_parts(cfg, nc),
                input: slice::from_raw_parts(x, nx),
                spectrum: slice::from_raw_parts(z, nz / 2),
                forward: slice::from_raw_parts_mut(f, nf / 2),
                inverse: slice::from_raw_parts_mut(y, ny),
                pair: slice::from_raw_parts_mut(pair, np),
                pressure: slice::from_raw_parts_mut(pressure, words),
                times: slice::from_raw_parts_mut(times, nt),
            };
            run(trial).is_ok() as u32
        }
    };
}

export!(trial_suite_32, f32);
export!(trial_suite_64, f64);
