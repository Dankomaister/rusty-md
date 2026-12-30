//! Stable math operations shared by host expressions and device instructions.
pub(crate) const SQRT: u32 = 0;
pub(crate) const CBRT: u32 = 1;
pub(crate) const EXP: u32 = 2;
pub(crate) const LN: u32 = 3;
pub(crate) const LOG10: u32 = 4;
pub(crate) const LOG2: u32 = 5;
pub(crate) const SIN: u32 = 6;
pub(crate) const COS: u32 = 7;
pub(crate) const TAN: u32 = 8;
pub(crate) const ASIN: u32 = 9;
pub(crate) const ACOS: u32 = 10;
pub(crate) const ATAN: u32 = 11;
pub(crate) const SINH: u32 = 12;
pub(crate) const COSH: u32 = 13;
pub(crate) const TANH: u32 = 14;
pub(crate) const FLOOR: u32 = 15;
pub(crate) const CEIL: u32 = 16;
pub(crate) const ROUND: u32 = 17;
pub(crate) const TRUNC: u32 = 18;
pub(crate) const POWF: u32 = 19;
pub(crate) const ATAN2: u32 = 20;
pub(crate) const HYPOT: u32 = 21;
pub(crate) fn evaluate(op: u32, x: f64, y: f64) -> f64 {
    match op {
        SQRT => x.sqrt(),
        CBRT => x.cbrt(),
        EXP => x.exp(),
        LN => x.ln(),
        LOG10 => x.log10(),
        LOG2 => x.log2(),
        SIN => x.sin(),
        COS => x.cos(),
        TAN => x.tan(),
        ASIN => x.asin(),
        ACOS => x.acos(),
        ATAN => x.atan(),
        SINH => x.sinh(),
        COSH => x.cosh(),
        TANH => x.tanh(),
        FLOOR => x.floor(),
        CEIL => x.ceil(),
        ROUND => x.round(),
        TRUNC => x.trunc(),
        POWF => x.powf(y),
        ATAN2 => x.atan2(y),
        HYPOT => hypot(x, y),
        _ => f64::NAN,
    }
}

// Both host and device math libraries can misclassify overflow within
// one ulp of MAX. Only operands in the top exponent range can reach it.
fn hypot(a: f64, b: f64) -> f64 {
    let x = a.abs().max(b.abs());
    if x <= f64::MAX * 0.5 || !a.is_finite() || !b.is_finite() {
        return a.hypot(b);
    }
    let y = a.abs().min(b.abs());
    if y <= x / (1 << 27) as f64 {
        // The increment y² / (hypot(x,y) + x) is below half an ulp.
        return x;
    }

    // Measure lengths in half ulps of x (2^970). Then x and every
    // rounding midpoint are integers. For y² retain the integer part and
    // whether any fractional bit is set. Both operands are normal and
    // their exponents differ by at most 27, so the shift is at most 54.
    let significand = |v: f64| (v.to_bits() & ((1 << 52) - 1)) | (1 << 52);
    let square = |n: u64| n as u128 * n as u128;
    let shift = 2 * ((x.to_bits() >> 52) - (y.to_bits() >> 52));
    let yy = square(2 * significand(y));
    let fractional = (yy >> shift) << shift != yy;
    let mut lo = significand(x);
    let mut hi = 1_u64 << 53;
    let sum = square(2 * lo) + (yy >> shift);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let threshold = square(2 * mid + 1);
        if sum > threshold || (sum == threshold && (fractional || mid & 1 != 0)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    // Round ties to even, including the final midpoint before infinity.
    f64::from_bits(f64::INFINITY.to_bits() - (1 << 53) + lo)
}
