use crystal::Sim;
use std::io::Write;
fn main() {
    let a: Vec<f64> = std::env::args().skip(1).take(4).map(|x| x.parse().unwrap()).collect();
    let (r, pb, n, steps) = (a[0], a[1], a[2] as usize, a[3] as u32);
    let path = std::env::args().nth(5).unwrap();
    let mut s = Sim::new(n); s.r = r; s.set_psibar(pb); s.reset(0.0);
    s.seed(n as f64 / 2.0, n as f64 / 2.0, 2.0, 0.0);
    s.step(steps);
    let (lo, hi) = s.psi.iter().fold((f64::MAX, f64::MIN), |(a, b), &p| (a.min(p), b.max(p)));
    let mut f = std::fs::File::create(path).unwrap();
    write!(f, "P5 {n} {n} 255\n").unwrap();
    f.write_all(&s.psi.iter().map(|p| ((p - lo) / (hi - lo) * 255.0) as u8).collect::<Vec<_>>()).unwrap();
}
