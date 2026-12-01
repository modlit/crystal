use crystal::Sim;
// Single centre seed; print crystal area fraction (|psi - psibar| > 0.15 within a 5x5 window max) over steps.
fn frac(s: &Sim) -> f64 {
    let n = s.n; let mut c = 0;
    for i in 0..n { for j in 0..n {
        let mut m: f64 = 0.0;
        for di in -2i64..=2 { for dj in -2i64..=2 {
            let k = ((i as i64 + di).rem_euclid(n as i64) as usize) * n + (j as i64 + dj).rem_euclid(n as i64) as usize;
            m = m.max((s.psi[k] - s.psibar).abs());
        }}
        if m > 0.15 { c += 1; }
    }}
    c as f64 / (n * n) as f64
}
fn main() {
    let a: Vec<f64> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (r, pb, dt) = (a[0], a[1], a[2]);
    let mut s = Sim::new(256); s.r = r; s.dt = dt; s.set_psibar(pb); s.reset(0.0);
    s.seed(128.0, 128.0, 2.0, 0.2);
    let mut out = String::new();
    for k in 0..12 { s.step(250); out += &format!("{:.2} ", frac(&s)); let _ = k; }
    println!("r={r} pb={pb} dt={dt}: frac every 250 steps: {out}");
}
