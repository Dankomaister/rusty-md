//! Generate real spherical harmonics and invariant polynomials directly
//! from their defining recurrences. No model data enters the build.
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write;

const DEGREE: usize = 8;
fn factorial(n: i32) -> f64 {
    (2..=n).map(f64::from).product()
}
fn derivative(p: &[f64]) -> Vec<f64> {
    p.iter()
        .enumerate()
        .skip(1)
        .map(|(i, &a)| i as f64 * a)
        .collect()
}

// Horner evaluation in z², exploiting parity.
fn polynomial(p: &[f64], scale: f64) -> String {
    if p.is_empty() {
        return "v(0.0)".into();
    }
    let mut result = format!("v({:?})", p.last().unwrap() * scale);
    let mut i = p.len() - 1;
    while i >= 2 {
        i -= 2;
        result = format!("fma({result},z2,v({:?}))", p[i] * scale);
    }
    if i == 1 {
        result = format!("mul({result},z)");
    }
    result
}

fn harmonics(code: &mut String, wide: bool) {
    // Real and imaginary parts of (x+iy)^m times the m-th derivative
    // of P_l(z). Only values need to be retained for differentiation.
    code.push_str("#[allow(clippy::all)]\n");
    if wide {
        code.push_str(
            r#"
#[target_feature(enable="avx512f,avx512dq,avx512vl,fma")]
fn harmonics([x,y,z]:[V;3],l_max:usize,h:&mut[V]) {
    let v=_mm512_set1_pd;
    let mul=_mm512_mul_pd;
    let sub=_mm512_sub_pd;
    let fma=_mm512_fmadd_pd;
"#,
        );
    } else {
        code.push_str(
            r#"
pub(crate) fn harmonics([x,y,z]:Vec3,l_max:usize,h:&mut[f64]) {
    let v=|a:f64|a;
    let mul=|a:f64,b:f64|a*b;
    let sub=|a:f64,b:f64|a-b;
    let fma=|a:f64,b:f64,c:f64| if FUSED {a.mul_add(b,c)} else {a*b+c};
"#,
        );
    }
    code.push_str("if l_max==0 {return;} let z2=mul(z,z); let c0=v(1.0); let s0=v(0.0);\n");
    let mut older = vec![0.];
    let mut prev = vec![1.];
    let mut index = 0;
    for l in 1..=DEGREE {
        let mut p = vec![0.; l + 1];
        for (i, &v) in prev.iter().enumerate() {
            p[i + 1] = v * (2 * l - 1) as f64 / l as f64;
        }
        for (i, &v) in older.iter().enumerate() {
            p[i] -= v * (l - 1) as f64 / l as f64;
        }
        older = prev;
        prev = p.clone();
        let k = l - 1;
        writeln!(
            code,
            "let c{l}=sub(mul(x,c{k}),mul(y,s{k})); let s{l}=fma(y,c{k},mul(x,s{k}));"
        )
        .unwrap();
        for m in 0..=l {
            let norm = (((2 * l + 1) as f64 / (4. * PI))
                * if m == 0 {
                    1.
                } else {
                    2. * factorial((l - m) as i32) / factorial((l + m) as i32)
                })
            .sqrt();
            let a = polynomial(&p, norm);
            p = derivative(&p);
            if m == 0 {
                writeln!(code, "h[{index}]={a};").unwrap();
                index += 1;
            } else {
                let next = index + 1;
                writeln!(
                    code,
                    "let a={a}; h[{index}]=mul(a,c{m}); h[{next}]=mul(a,s{m});"
                )
                .unwrap();
                index += 2;
            }
        }
        if l < DEGREE {
            writeln!(code, "if l_max=={l} {{return;}}").unwrap();
        }
    }
    code.push_str("}\n");
}

fn parity(n: i32) -> f64 {
    if n % 2 == 0 { 1. } else { -1. }
}

// Racah sum for the Wigner 3j symbol, with m1+m2+m3 = 0.
fn wigner([a, b, c]: [i32; 3], [i, j, k]: [i32; 3]) -> f64 {
    let triangle = factorial(a + b - c) * factorial(a - b + c) * factorial(b + c - a)
        / factorial(a + b + c + 1);
    let mag = [a + i, a - i, b + j, b - j, c + k, c - k]
        .map(factorial)
        .iter()
        .product::<f64>();
    let lower = 0.max(b - c - i).max(a + j - c);
    let upper = (a + b - c).min(a - i).min(b + j);
    let sum: f64 = (lower..=upper)
        .map(|t| {
            let denom = [
                t,
                a + b - c - t,
                a - i - t,
                b + j - t,
                c - b + i + t,
                c - a - j + t,
            ];
            parity(t) / denom.map(factorial).iter().product::<f64>()
        })
        .sum();
    parity(a - b - k) * (triangle * mag).sqrt() * sum
}

// A complex Y_lm has one or two terms in the real tesseral basis.
// Return (component, coefficient, power of the imaginary unit).
fn real_terms(l: i32, m: i32) -> Vec<(i32, f64, i32)> {
    let start = l * l - 1;
    if m == 0 {
        return vec![(start, 1., 0)];
    }
    let cos = start + 2 * m.abs() - 1;
    let weight = if m > 0 { parity(m) } else { 1. } * std::f64::consts::FRAC_1_SQRT_2;
    vec![(cos, weight, 0), (cos + 1, weight * m.signum() as f64, 1)]
}
fn terms(degrees: [i32; 3]) -> BTreeMap<[i32; 3], f64> {
    let [a, b, c] = degrees;
    let mut result = BTreeMap::new();
    for i in -a..=a {
        for j in -b..=b {
            let k = -i - j;
            if k.abs() > c {
                continue;
            }
            let w = wigner(degrees, [i, j, k]);
            for (p, x, x_i) in real_terms(a, i) {
                for (q, y, y_i) in real_terms(b, j) {
                    for (r, z, z_i) in real_terms(c, k) {
                        let phase = x_i + y_i + z_i;
                        if phase % 2 == 1 {
                            continue;
                        }
                        let mut key = [p, q, r];
                        key.sort_unstable();
                        *result.entry(key).or_default() += parity(phase / 2) * x * y * z * w;
                    }
                }
            }
        }
    }
    result.retain(|_, v: &mut f64| v.abs() > 1e-14);
    result
}

fn invariants(code: &mut String, wide: bool) {
    // Generate the value and adjoint of each sparse coupling together.
    // The quartic 1111 term is (7/15) times the squared l=1 power.
    code.push_str("#[allow(clippy::all)]\n");
    if wide {
        code.push_str(
            r#"
#[target_feature(enable="avx512f,avx512dq,avx512vl,fma")]
fn extra<const BACK:bool>(which:usize,s:&[V],g:&mut [V],scale:V)->V {
    let v=_mm512_set1_pd;
    let mul=_mm512_mul_pd;
    let fma=_mm512_fmadd_pd;
"#,
        );
    } else {
        code.push_str(
            r#"
pub(crate) fn extra<const BACK:bool>(which:usize,s:&[f64],g:&mut [f64],scale:f64)->f64 {
    let v=|a:f64|a;
    let mul=|a:f64,b:f64|a*b;
    let fma=|a:f64,b:f64,c:f64| if FUSED {a.mul_add(b,c)} else {a*b+c};
"#,
        );
    }
    code.push_str(
        r#"
    let mut value=v(0.0);
    match which {
    1 => {
        let norm=fma(s[2],s[2],fma(s[1],s[1],mul(s[0],s[0])));
        if BACK {
            let t=mul(mul(scale,v(28.0/15.0)),norm);
            for i in 0..3 {g[i]=fma(t,s[i],g[i]);}
        } else {value=mul(mul(v(7.0/15.0),norm),norm);}
    }
"#,
    );
    for (key, l) in [
        (0, [2, 2, 2]),
        (2, [1, 1, 2]),
        (3, [1, 2, 3]),
        (4, [2, 3, 3]),
        (5, [1, 3, 4]),
    ] {
        let n = l[2] * (l[2] + 2);
        writeln!(
            code,
            "{key} => {{ assert!(s.len()>={n}); if BACK{{assert!(g.len()>={n});}}"
        )
        .unwrap();
        // Factor the cubic by its first moment. In reverse, group by
        // the differentiated moment and combine repeated powers before
        // applying the network derivative once per output component.
        let mut partials = BTreeMap::<i32, BTreeMap<[i32; 2], f64>>::new();
        let mut forward = BTreeMap::<i32, Vec<_>>::new();
        for ([a, b, c], w) in terms(l) {
            for [i, j, k] in [[a, b, c], [b, a, c], [c, a, b]] {
                *partials.entry(i).or_default().entry([j, k]).or_default() += w;
            }
            forward.entry(a).or_default().push((b, c, w));
        }
        code.push_str("if BACK {");
        for (i, p) in partials {
            writeln!(code, "let mut p=v(0.0);").unwrap();
            for ([j, k], w) in p {
                writeln!(code, "p=fma(mul(v({w:?}),s[{j}]),s[{k}],p);").unwrap();
            }
            writeln!(code, "g[{i}]=fma(scale,p,g[{i}]);").unwrap();
        }

        code.push_str("}else{");
        for (i, p) in forward {
            writeln!(code, "let mut p=v(0.0);").unwrap();
            for (j, k, w) in p {
                writeln!(code, "p=fma(mul(v({w:?}),s[{j}]),s[{k}],p);").unwrap();
            }
            writeln!(code, "value=fma(s[{i}],p,value);").unwrap();
        }
        code.push_str("}}\n");
    }
    code.push_str("_=>unreachable!(), } value }\n");
}

// Contract the rotation generators in the same real basis. For a unit
// vector u and h = Y(u), let g = dU/dh and L = u × ∇. We accumulate
// (a,b,c) = sum_i g_i L h_i and return ((a,b,c) × u) / r. This equals
// the projected gradient (I - uuᵀ) ∇U / r without storing ∇h_i.
//
// Within a band L_z couples cos(mφ) and sin(mφ) with weight m. L_x
// and L_y couple adjacent orders m and m+1. Acting on the normalized
// Legendre form above gives weight sqrt((l-m)(l+m+1))/2, times sqrt(2)
// at m=0 (no sine partner). Each generator is skew-symmetric, so each
// index pair contributes a difference of two products g_i h_j - g_j h_i.
fn rotation(code: &mut String, wide: bool) {
    code.push_str("#[allow(clippy::all)]\n");
    if wide {
        code.push_str(
            r#"
#[target_feature(enable="avx512f,avx512dq,avx512vl,fma")]
fn angular_gradient([x,y,z]:[V;3], inverse:V, h:&[V], g:&[V], l_max:usize)->[V;3] {
    let v=_mm512_set1_pd;
    let mul=_mm512_mul_pd;
    let fma=_mm512_fmadd_pd;
    let fms=_mm512_fmsub_pd;
    let neg=_mm512_fnmadd_pd;
    let (mut a,mut b,mut c)=(ZERO,ZERO,ZERO);
"#,
        );
    } else {
        code.push_str(
            r#"
pub(crate) fn angular_gradient([x,y,z]:Vec3,inverse:f64,h:&[f64],g:&[f64],l_max:usize)->Vec3 {
    let v=|a:f64|a;
    let mul=|a:f64,b:f64|a*b;
    let fma=|a:f64,b:f64,c:f64| if FUSED {a.mul_add(b,c)} else {a*b+c};
    let fms=|a:f64,b:f64,c:f64| if FUSED {a.mul_add(b,-c)} else {a*b-c};
    let neg=|a:f64,b:f64,c:f64| if FUSED {(-a).mul_add(b,c)} else {c-a*b};
    let (mut a,mut b,mut c)=(0.,0.,0.);
"#,
        );
    }
    for l in 1..=DEGREE {
        let start = l * l - 1;
        writeln!(code, "if l_max>={l} {{").unwrap();
        for m in 0..l {
            let cm = start + (2 * m).saturating_sub(1);
            let cc = start + 2 * m + 1;
            let sm = cm + 1;
            let sc = cc + 1;
            let factor = (((l - m) * (l + m + 1)) as f64 / if m == 0 { 2. } else { 4. }).sqrt();
            writeln!(
                code,
                "
                let dx=fms(g[{cm}],h[{sc}],mul(g[{sc}],h[{cm}]));
                let dy=fms(g[{cc}],h[{cm}],mul(g[{cm}],h[{cc}]));"
            )
            .unwrap();
            if m != 0 {
                writeln!(
                    code,
                    "
                    let dx=fma(g[{cc}],h[{sm}],neg(g[{sm}],h[{cc}],dx));
                    let dy=fma(g[{sc}],h[{sm}],neg(g[{sm}],h[{sc}],dy));"
                )
                .unwrap();
            }
            writeln!(
                code,
                "
                let dz=fms(g[{sc}],h[{cc}],mul(g[{cc}],h[{sc}]));
                a=fma(v({factor:?}),dx,a);
                b=fma(v({factor:?}),dy,b);
                c=fma(v({}.0),dz,c);",
                m + 1
            )
            .unwrap();
        }
        code.push_str("}\n");
    }
    code.push_str(
        "
        [mul(inverse,fms(b,z,mul(c,y))),
         mul(inverse,fms(c,x,mul(a,z))),
         mul(inverse,fms(a,y,mul(b,x)))]
    }\n",
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let mut code = String::new();
    harmonics(&mut code, false);
    invariants(&mut code, false);
    let dir = std::env::var_os("OUT_DIR").unwrap();
    // Inlining the CUDA rotation exposes the compile-time adjoint length
    // and lets the compiler eliminate its thread-local stack allocation.
    let mut device = code.clone();
    device.push_str("#[inline(always)]\n");
    rotation(&mut device, false);
    // Specialize the same generated harmonic polynomials for the
    // mixed CUDA path, leaving both CPU sources untouched.
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        std::fs::write(
            std::path::Path::new(&dir).join("device_angular32.rs"),
            device.replace("f64", "f32"),
        )
        .unwrap();
    }
    std::fs::write(std::path::Path::new(&dir).join("device_angular.rs"), device).unwrap();
    rotation(&mut code, false);
    std::fs::write(std::path::Path::new(&dir).join("angular.rs"), code).unwrap();
    let mut wide = String::new();
    harmonics(&mut wide, true);
    invariants(&mut wide, true);
    rotation(&mut wide, true);
    std::fs::write(std::path::Path::new(&dir).join("wide_angular.rs"), wide).unwrap();
}
