//! 2D conserved phase-field crystal (Elder et al. 2002, Elder & Grant 2004).
//! dpsi/dt = lap[(r + (1+lap)^2) psi + psi^3], periodic, pseudo-spectral, semi-implicit
//! with a stabilising linear split of the cubic term.

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

type C = Complex<f64>;

pub struct Sim {
    pub n: usize,
    pub dx: f64,
    pub r: f64,
    pub psibar: f64,
    pub dt: f64,
    pub psi: Vec<f64>,
    out: Vec<f32>,
    hat: Vec<C>,
    buf: Vec<C>,
    col: Vec<C>,
    scratch: Vec<C>,
    k2: Vec<f64>,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    rng: u64,
    pub steps: u64,
    /// Thermal noise strength (conserved: enters as a divergence, so it never changes the mean).
    pub noise: f64,
    /// Per-pixel tilt map: -1 liquid, [0,1) lattice angle / 60deg, 2+angle for atoms without six neighbours.
    pub orient: Vec<f32>,
    pub atoms: u32,
    pub defects: u32,
}

const STAB: f64 = 1.0; // implicit share of the cubic term's linearisation

impl Sim {
    pub fn new(n: usize) -> Sim {
        let mut p = FftPlanner::new();
        let fwd = p.plan_fft_forward(n);
        let inv = p.plan_fft_inverse(n);
        let sl = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        let dx = PI / 4.0;
        let mut k2 = vec![0.0; n * n];
        let kk = |i: usize| {
            let m = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
            2.0 * PI * m / (n as f64 * dx)
        };
        for i in 0..n {
            for j in 0..n {
                k2[i * n + j] = kk(i).powi(2) + kk(j).powi(2);
            }
        }
        Sim {
            n, dx, r: -0.6, psibar: -0.42, dt: 0.5,
            psi: vec![0.0; n * n], out: vec![0.0; n * n],
            hat: vec![C::default(); n * n], buf: vec![C::default(); n * n],
            col: vec![C::default(); n], scratch: vec![C::default(); sl.max(1)],
            k2, fwd, inv, rng: 0x9E3779B97F4A7C15, steps: 0,
            noise: 0.0, orient: vec![-1.0; n * n], atoms: 0, defects: 0,
        }
    }

    fn rand(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }

    fn fft2(&mut self, forward: bool) {
        let n = self.n;
        let f = if forward { self.fwd.clone() } else { self.inv.clone() };
        for row in self.buf.chunks_exact_mut(n) {
            f.process_with_scratch(row, &mut self.scratch);
        }
        for j in 0..n {
            for i in 0..n { self.col[i] = self.buf[i * n + j]; }
            f.process_with_scratch(&mut self.col, &mut self.scratch);
            for i in 0..n { self.buf[i * n + j] = self.col[i]; }
        }
    }

    fn sync_hat(&mut self) {
        for (b, &p) in self.buf.iter_mut().zip(&self.psi) { *b = C::new(p, 0.0); }
        self.fft2(true);
        self.hat.copy_from_slice(&self.buf);
    }

    pub fn reset(&mut self, noise: f64) {
        for i in 0..self.psi.len() {
            let u = self.rand();
            self.psi[i] = self.psibar + noise * (u - 0.5);
        }
        self.fix_mean();
        self.sync_hat();
        self.steps = 0;
    }

    fn fix_mean(&mut self) {
        let m = self.psi.iter().sum::<f64>() / self.psi.len() as f64;
        let d = self.psibar - m;
        for p in &mut self.psi { *p += d; }
    }

    pub fn set_psibar(&mut self, pb: f64) {
        self.psibar = pb;
        self.fix_mean();
        self.sync_hat();
    }

    pub fn step(&mut self, count: u32) {
        let nn = (self.n * self.n) as f64;
        for _ in 0..count {
            for (b, &p) in self.buf.iter_mut().zip(&self.psi) {
                *b = C::new(p * p * p - STAB * p, 0.0);
            }
            self.fft2(true);
            let amp = self.noise * (self.dt.sqrt()) * (self.n as f64);
            for i in 0..self.hat.len() {
                let k2 = self.k2[i];
                let l = self.r + (1.0 - k2).powi(2) + STAB;
                let mut kick = C::default();
                if amp > 0.0 && k2 > 0.0 {
                    let (a, b) = (self.rand() - 0.5, self.rand() - 0.5);
                    kick = C::new(a, b) * (amp * 2.45 * k2.sqrt());
                }
                self.hat[i] = (self.hat[i] - self.dt * k2 * self.buf[i] + kick) / (1.0 + self.dt * k2 * l);
            }
            self.buf.copy_from_slice(&self.hat);
            self.fft2(false);
            for (p, b) in self.psi.iter_mut().zip(&self.buf) { *p = b.re / nn; }
            self.steps += 1;
        }
    }

    /// One-mode hexagonal amplitude, with the root that minimises the free energy for either sign of psibar.
    pub fn amplitude(r: f64, pb: f64) -> f64 {
        let s = -15.0 * r - 36.0 * pb * pb;
        let sg = if pb < 0.0 { -1.0 } else { 1.0 };
        sg * 0.8 * (pb.abs() + s.max(0.0).sqrt() / 3.0)
    }

    /// Plant a hexagonal seed centred at (cx, cy) in grid units, radius in lattice spacings.
    pub fn seed(&mut self, cx: f64, cy: f64, radius: f64, theta: f64) {
        let n = self.n as isize;
        let a = 4.0 * PI / 3f64.sqrt();
        let rad = radius * a / self.dx; // grid units
        let mut amp = Self::amplitude(self.r, self.psibar);
        if amp.abs() < 0.1 { amp = -0.5; }
        let q = 3f64.sqrt() / 2.0;
        let (s, c) = theta.sin_cos();
        let span = (rad + 4.0).ceil() as isize;
        for di in -span..=span {
            for dj in -span..=span {
                let d = ((di * di + dj * dj) as f64).sqrt();
                let w = 0.5 * (1.0 - ((d - rad) / 1.5).tanh());
                if w < 1e-3 { continue; }
                let i = (cy as isize + di).rem_euclid(n) as usize;
                let j = (cx as isize + dj).rem_euclid(n) as usize;
                let x = (cx.floor() + dj as f64) * self.dx;
                let y = (cy.floor() + di as f64) * self.dx;
                let xr = c * x + s * y;
                let yr = -s * x + c * y;
                let hex = (q * xr).cos() * (q * yr / 3f64.sqrt()).cos()
                    - 0.5 * (2.0 * q * yr / 3f64.sqrt()).cos();
                let target = self.psibar + amp * hex;
                let k = i * self.n + j;
                self.psi[k] = (1.0 - w) * self.psi[k] + w * target;
            }
        }
        self.fix_mean();
        self.sync_hat();
    }

    /// Find atoms (density peaks), measure each one's lattice angle from its neighbours, paint the tilt map.
    pub fn analyse(&mut self) {
        let n = self.n;
        let ni = n as isize;
        let at = |i: isize, j: isize| self.psi[(i.rem_euclid(ni) as usize) * n + j.rem_euclid(ni) as usize];
        let thr = self.psibar + 0.12;
        let mut peaks: Vec<(f64, f64)> = Vec::new();
        for i in 0..ni {
            for j in 0..ni {
                let v = at(i, j);
                if v < thr { continue; }
                let mut top = true;
                'n: for di in -1..=1 { for dj in -1..=1 {
                    if (di, dj) != (0, 0) && at(i + di, j + dj) > v { top = false; break 'n; }
                }}
                if top {
                    // sub-pixel: parabola through the neighbours on each axis
                    let sub = |m: f64, c: f64, p: f64| { let d = m - 2.0 * c + p; if d < 0.0 { 0.5 * (m - p) / d } else { 0.0 } };
                    let y = i as f64 + sub(at(i - 1, j), v, at(i + 1, j));
                    let x = j as f64 + sub(at(i, j - 1), v, at(i, j + 1));
                    peaks.push((x, y));
                }
            }
        }
        let apx = 4.0 * PI / 3f64.sqrt() / self.dx;
        let rc = 1.3 * apx;
        let cells = ((n as f64 / rc).floor() as usize).max(1);
        let cs = n as f64 / cells as f64;
        let mut grid: Vec<Vec<usize>> = vec![Vec::new(); cells * cells];
        for (k, &(x, y)) in peaks.iter().enumerate() {
            let cx = ((x / cs) as usize).min(cells - 1);
            let cy = ((y / cs) as usize).min(cells - 1);
            grid[cy * cells + cx].push(k);
        }
        let nf = n as f64;
        let wrap = |d: f64| if d > nf / 2.0 { d - nf } else if d < -nf / 2.0 { d + nf } else { d };
        for o in self.orient.iter_mut() { *o = -1.0; }
        let (mut atoms, mut defects) = (0, 0);
        let rad = 0.6 * apx;
        let ci = cells as isize;
        for &(x, y) in &peaks {
            let (cx, cy) = (((x / cs) as isize).min(ci - 1), ((y / cs) as isize).min(ci - 1));
            let (mut sc, mut ss, mut cnt) = (0.0, 0.0, 0);
            let (mut bx, mut by) = (0.0, 0.0); // sum of unit bond vectors: large when all neighbours are on one side
            for dy in -1..=1 { for dx in -1..=1 {
                for &k in &grid[((cy + dy).rem_euclid(ci) * ci + (cx + dx).rem_euclid(ci)) as usize] {
                    let (px, py) = peaks[k];
                    let (ex, ey) = (wrap(px - x), wrap(py - y));
                    let d2 = ex * ex + ey * ey;
                    if d2 > 1e-6 && d2 < rc * rc {
                        let phi = ey.atan2(ex);
                        sc += (6.0 * phi).cos(); ss += (6.0 * phi).sin(); cnt += 1;
                        let d = d2.sqrt(); bx += ex / d; by += ey / d;
                    }
                }
            }}
            if cnt < 2 { continue; } // stray bump in the liquid
            atoms += 1;
            let ang = (ss.atan2(sc) / (2.0 * PI)).rem_euclid(1.0) as f32;
            // An atom on a crystal's free edge has fewer than six neighbours, all on one side; that is a surface, not a misfit.
            let surface = (bx * bx + by * by).sqrt() > 0.9;
            let val = if cnt == 6 || surface { ang } else { defects += 1; 2.0 + ang };
            let r = rad.ceil() as isize;
            for di in -r..=r { for dj in -r..=r {
                let (py, px) = (y.round() as isize + di, x.round() as isize + dj);
                let (fy, fx) = (py as f64 - y, px as f64 - x);
                if fx * fx + fy * fy <= rad * rad {
                    self.orient[(py.rem_euclid(ni) * ni + px.rem_euclid(ni)) as usize] = val;
                }
            }}
        }
        self.atoms = atoms;
        self.defects = defects;
    }

    pub fn snapshot(&mut self) -> &[f32] {
        for (o, &p) in self.out.iter_mut().zip(&self.psi) { *o = p as f32; }
        &self.out
    }
}

// ---- wasm exports ----
static mut SIM: Option<Sim> = None;

#[allow(static_mut_refs)]
fn sim() -> &'static mut Sim { unsafe { SIM.as_mut().unwrap() } }

#[no_mangle] pub extern "C" fn init(n: u32) { unsafe { SIM = Some(Sim::new(n as usize)); } }
#[no_mangle] pub extern "C" fn reset(noise: f64) { sim().reset(noise) }
#[no_mangle] pub extern "C" fn set_r(r: f64) { sim().r = r }
#[no_mangle] pub extern "C" fn set_dt(dt: f64) { sim().dt = dt }
#[no_mangle] pub extern "C" fn set_psibar(pb: f64) { sim().set_psibar(pb) }
#[no_mangle] pub extern "C" fn step(count: u32) { sim().step(count) }
#[no_mangle] pub extern "C" fn seed(x: f64, y: f64, radius: f64, theta: f64) { sim().seed(x, y, radius, theta) }
#[no_mangle] pub extern "C" fn snapshot() -> *const f32 { sim().snapshot().as_ptr() }
#[no_mangle] pub extern "C" fn set_noise(a: f64) { sim().noise = a }
#[no_mangle] pub extern "C" fn analyse() -> *const f32 { let s = sim(); s.analyse(); s.orient.as_ptr() }
#[no_mangle] pub extern "C" fn atoms() -> u32 { sim().atoms }
#[no_mangle] pub extern "C" fn defects() -> u32 { sim().defects }
#[no_mangle] pub extern "C" fn steps() -> f64 { sim().steps as f64 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conserves_mass_and_crystallises() {
        let mut s = Sim::new(64);
        s.reset(0.0);
        s.seed(32.0, 32.0, 2.0, 0.3);
        let m0: f64 = s.psi.iter().sum::<f64>() / 4096.0;
        s.step(2000);
        let m1: f64 = s.psi.iter().sum::<f64>() / 4096.0;
        assert!((m0 - m1).abs() < 1e-10, "{m0} {m1}");
        let var: f64 = s.psi.iter().map(|p| (p - m1).powi(2)).sum::<f64>() / 4096.0;
        assert!(var.sqrt() > 0.1, "no crystal, std {}", var.sqrt());
        assert!(s.psi.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn single_seed_is_one_grain_with_its_angle() {
        let mut s = Sim::new(128);
        s.r = -0.4; s.set_psibar(-0.38); s.reset(0.0);
        let theta = 20f64.to_radians();
        s.seed(64.0, 64.0, 3.0, theta);
        s.step(600);
        s.analyse();
        assert!(s.atoms > 30, "atoms {}", s.atoms);
        // interior atoms should agree on one angle; bonds at theta+k*60deg, angle stored mod 60deg
        let good: Vec<f32> = s.orient.iter().copied().filter(|&o| (0.0..1.0).contains(&o)).collect();
        let (c, sn) = good.iter().fold((0.0, 0.0), |(c, s), &o| (c + (o as f64 * 2.0 * PI).cos(), s + (o as f64 * 2.0 * PI).sin()));
        let mean = (sn.atan2(c) / (2.0 * PI)).rem_euclid(1.0) * 60.0;
        let order = (c * c + sn * sn).sqrt() / good.len() as f64;
        assert!(order > 0.95, "grain not uniform: {order}");
        // the seed's rows lie along theta+30deg (bond directions of this hex form), so allow either convention
        let diff = |a: f64, b: f64| { let d = (a - b).rem_euclid(60.0); d.min(60.0 - d) };
        assert!(diff(mean, 20.0) < 3.0 || diff(mean, 50.0) < 3.0, "mean angle {mean}");
        // a lone crystal's edge is a surface, not a row of misfits
        assert!((s.defects as f64) < 0.1 * s.atoms as f64, "defects {} of {}", s.defects, s.atoms);
    }

    #[test]
    fn grain_boundary_has_misfits() {
        let mut s = Sim::new(128);
        s.r = -0.4; s.set_psibar(-0.355); s.reset(0.0);
        s.seed(40.0, 64.0, 3.0, 0.0);
        s.seed(88.0, 64.0, 3.0, 25f64.to_radians());
        s.step(3000);
        s.analyse();
        assert!(s.defects >= 4, "defects {} of {}", s.defects, s.atoms);
    }

    #[test]
    fn noise_keeps_mass_and_liquid() {
        let mut s = Sim::new(64);
        s.r = -0.4; s.set_psibar(-0.38); s.reset(0.0); s.noise = 0.03;
        s.step(3000);
        let m: f64 = s.psi.iter().sum::<f64>() / 4096.0;
        assert!((m + 0.38).abs() < 1e-9);
        let sd = (s.psi.iter().map(|p| (p - m).powi(2)).sum::<f64>() / 4096.0).sqrt();
        assert!(sd > 0.003 && sd < 0.08, "liquid sd {sd}");
    }
}
