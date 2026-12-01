use crystal::Sim;
use std::io::Write;
fn main() {
    let n: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(256);
    let steps: u32 = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(3000);
    let mut s = Sim::new(n);
    s.reset(0.0);
    let f = n as f64;
    for (x, y, t) in [(0.25, 0.3, 0.1), (0.7, 0.25, 0.6), (0.5, 0.75, 0.35), (0.15, 0.8, 0.9)] {
        s.seed(x * f, y * f, 2.0, t);
    }
    let t0 = std::time::Instant::now();
    s.step(steps);
    eprintln!("{} steps at {}^2: {:.2} ms/step", steps, n, t0.elapsed().as_secs_f64() * 1e3 / steps as f64);
    let (lo, hi) = s.psi.iter().fold((f64::MAX, f64::MIN), |(a, b), &p| (a.min(p), b.max(p)));
    let mut out = std::fs::File::create(std::env::args().nth(3).unwrap_or("snap.pgm".into())).unwrap();
    write!(out, "P5 {} {} 255\n", n, n).unwrap();
    out.write_all(&s.psi.iter().map(|p| ((p - lo) / (hi - lo) * 255.0) as u8).collect::<Vec<_>>()).unwrap();
}
