//! Eight independent mixed NEP environments share a pair of matrix
//! products. Factored networks consume consecutive rows. The other
//! networks group centers by species on device at list rebuild.
//! Columns never interact, even when the reservation order changes.
use super::{Array, COUNTERS, Plan, REQUIRED, View, bands, environment, mixed};
use cuda_device::{SharedArray, thread, warp, wmma::mma_m16n8k16_f32_f16 as mma};

const SITES: usize = 8;

/// Choose once for all ranks. Below 24 wide blocks or 48 narrow ones,
/// parallelism across centers pays more than weight reuse. Bound the
/// order table at four indices per center.
pub(in crate::cuda) fn size(width: usize, types: usize, sites: usize) -> u16 {
    if (1..=4).contains(&types) && width * sites >= 24 * 1024 {
        SITES as u16
    } else {
        0
    }
}

/// A weight tile contains 16 rows and 16 columns. Each lane needs
/// two adjacent columns of two rows in each half of the tile.
/// Both full-warp reads are contiguous and 16-byte aligned.
#[inline(always)]
pub(super) fn weight_index(width: usize, row: usize, col: usize) -> usize {
    let tile = row / 16 * (width / 16) + col / 16;
    let lane = row % 8 * 4 + col % 8 / 2;
    (tile * 64 + col / 8 % 2 * 32 + lane) * 4 + row / 8 % 2 * 2 + col % 2
}

const WEIGHT: f32 = 8192.;
const INPUT: f32 = 16.;
const LOW: f32 = 4096.;
const LIMIT: f32 = 32768. / INPUT;

/// Use one word per operand. Recover the actual rounded high part,
/// including subnormals, before rounding the scaled remainder. For
/// |x| <= 32768 the largest residual is 8, so both halves fit.
#[inline(always)]
fn pack(x: f32) -> f32 {
    use cuda_device::convert::{cvt_f16x2_f32, cvt_f32_f16x2_lo};
    let high = cvt_f32_f16x2_lo(cvt_f16x2_f32(x, x));
    f32::from_bits(cvt_f16x2_f32(high, (x - high) * LOW))
}

#[inline(always)]
pub(super) fn weight(x: f32) -> f32 {
    // The setup policy bounds the magnitude of the folded weight by one.
    pack(x * WEIGHT)
}

#[inline(always)]
fn fragments(x: f32, y: f32) -> (u32, u32) {
    use cuda_device::prmt::prmt;
    let (a, b) = (x.to_bits(), y.to_bits());
    (prmt(a, b, 0x5410), prmt(a, b, 0x7632))
}

/// Each warp owns 16 output rows of all eight sites. A lane has two
/// rows and two columns of the product. In the forward pass it also
/// owns the corresponding activations and packs their derivatives
/// directly for the transposed pass.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // Keep all fragment indices static.
fn layer<const W: usize, const TRANSPOSE: bool>(
    p: &Plan,
    species: usize,
    inputs: Array<f32>,
    outputs: Array<f32>,
    need: u32,
) {
    let s = p.shape;
    let warp = thread::threadIdx_x() as usize / 32;
    let lane = warp::lane_id() as usize;
    let group = lane / 4;
    let t = lane % 4;
    let columns = if TRANSPOSE { s.hidden } else { s.inputs };
    let weights = p
        .mixed
        .w
        .offset((species * 2 + usize::from(TRANSPOSE)) * W * W);
    let mut neurons = [mixed::Neuron::default(); 2];
    if !TRANSPOSE {
        for j in 0..2 {
            let k = warp * 16 + group + j * 8;
            if k < s.hidden {
                neurons[j] = mixed::Neuron::load(p, species, k);
            }
        }
    }
    let mut total = [0_f32; 4];
    let mut cross = [0_f32; 4];
    let mut tail = [0_f32; 4];
    for chunk in 0..W / 32 {
        // Even a warp with only padding must publish its zeros before
        // the next layer consumes complete groups of 32 columns.
        if W == 128 && (chunk * 32 >= columns || (!TRANSPOSE && warp * 16 >= s.hidden)) {
            break;
        }
        for half in 0..2 {
            let k = chunk * 2 + half;
            let tile = warp * (W / 16) + k;
            let mut a = [0; 4];
            let mut da = [0; 4];
            let mut b = [0; 2];
            let mut db = [0; 2];
            for i in 0..2 {
                let offset = (tile * 64 + i * 32 + lane) * 4;
                // SAFETY: Setup initializes both padded matrices. Their
                // bases and all quartets within them are 16-byte aligned.
                let w = unsafe {
                    weights
                        .offset(offset)
                        .slice(4)
                        .as_ptr()
                        .cast::<mixed::Quartet>()
                        .read()
                }
                .0;
                for j in 0..2 {
                    (a[2 * i + j], da[2 * i + j]) = fragments(w[2 * j], w[2 * j + 1]);
                }
                let index = group * (W + 4) + k * 16 + i * 8 + t * 2;
                (b[i], db[i]) = fragments(inputs.get(index), inputs.get(index + 1));
            }
            // SAFETY: All lanes execute each operation in the m16n8k16
            // layout. Add leading products in FP32. Keep all three
            // corrections separate from the leading sum until the end.
            unsafe {
                let product = mma([0.; 4], a, b);
                for i in 0..4 {
                    total[i] += product[i];
                }
                cross = mma(cross, a, db);
                cross = mma(cross, da, b);
                tail = mma(tail, da, db);
            }
        }
    }
    for i in 0..4 {
        let row = warp * 16 + group + (i / 2) * 8;
        let col = t * 2 + i % 2;
        let correction = (cross[i] + tail[i] * (1. / LOW)) * (1. / LOW);
        let x = (total[i] + correction) * (1. / (WEIGHT * INPUT));
        let value = if TRANSPOSE {
            x
        } else if row >= s.hidden {
            0.
        } else {
            let site = inputs.get(col * (W + 4) + W).to_bits();
            if site == u32::MAX {
                0.
            } else {
                let factor = neurons[i / 2].activate(p, site as usize, row, x, need);
                // |tanh'| <= 1 and setup bounds each output weight by 64.
                pack(factor * INPUT)
            }
        };
        outputs.set(col * (W + 4) + row, value);
    }
}

/// Each octet reduces four radial channels over the same neighbors.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // Keep all register array indices static.
fn radial(v: &View, p: &Plan, row: usize, lane: usize, inputs: Array<f32>) {
    let s = p.shape;
    let span = p.row.get(row);
    let base = span.start * (s.nr + s.na);
    let degree = p.retained(v, row);
    let mut radial = [0_f32; 4];
    let mut k = lane % 8;
    while k < degree {
        for j in 0..4 {
            let n = 4 * j + lane / 8;
            if n < s.nr {
                radial[j] += p.mixed.g.get(base + n * span.pitch + k).value;
            }
        }
        k += 8;
    }
    for j in 0..4 {
        let n = 4 * j + lane / 8;
        let mut q = radial[j];
        q += warp::shuffle_down_f32(q, 4);
        q += warp::shuffle_down_f32(q, 2);
        q += warp::shuffle_down_f32(q, 1);
        if n < s.nr && lane.is_multiple_of(8) {
            inputs.set(n, q);
        }
    }
}

/// One warp owns a site. Each octet handles one of four basis
/// functions per iteration. Keep the same FP64 sums as the block path.
#[inline(always)]
fn factored(p: &Plan, row: usize, lane: usize, warp: usize, inputs: Array<f32>) {
    static mut SUMS: SharedArray<f64, { SITES * mixed::BASIS }> = SharedArray::UNINIT;
    // SAFETY: Each warp has a private column. One octet writes each
    // entry and the whole warp synchronizes before the matrix product.
    let sums = Array::<f64>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) } as u64)
        .offset(warp * mixed::BASIS);
    for j in 0..mixed::BASIS.div_ceil(4) {
        mixed::reduce_basis(p, row, lane / 8 + j * 4, lane % 8, sums);
    }
    warp::sync_mask(u32::MAX);
    if lane.wrapping_sub(16) < p.shape.nr {
        mixed::radial_input(p, sums, inputs, lane - 16);
    }
}

#[inline(always)]
#[allow(clippy::needless_range_loop)] // Keep all register array indices static.
fn angular<const FULL: bool, const FACTORED: bool>(
    p: &Plan,
    row: usize,
    lane: usize,
    output: Array<f32>,
) {
    let s = p.shape;
    let components = if FULL { 24 } else { s.nc };
    let span = p.row.get(row);
    let stored = if FACTORED { 0 } else { s.nr };
    let base = span.start * (stored + s.na);
    // Each quartet covers two angular channels. Reuse six harmonics
    // across the two channels and each projection across six components.
    let mut sums = [[0_f32; 6]; 2];
    let mut k = 0;
    let count = p.active(row);
    while k < count {
        let mut y = [0_f32; 6];
        for h in 0..6 {
            let c = 4 * h + lane % 4;
            if c < components {
                y[h] = p.mixed.y.get((span.start + k) * components + c);
            }
        }
        for j in 0..2 {
            let n = 8 * j + lane / 4;
            if n < s.na {
                let g = p.mixed.g.get(base + (stored + n) * span.pitch + k).value;
                for h in 0..6 {
                    sums[j][h] = y[h].mul_add(g, sums[j][h]);
                }
            }
        }
        k += 1;
    }
    for j in 0..2 {
        let n = 8 * j + lane / 4;
        if n < s.na {
            for h in 0..6 {
                let c = 4 * h + lane % 4;
                if c < components {
                    output.set(n * components + c, sums[j][h]);
                }
            }
        }
    }
}

pub(in crate::cuda) fn network<const W: usize, const FACTORED: bool>(
    v: &View,
    p: &Plan,
    need: u32,
) {
    if v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let s = p.shape;
    let count = |a| {
        if FACTORED {
            v.end - v.begin
        } else {
            p.used.get(COUNTERS + s.types + a) as usize
        }
    };
    let mut tile = environment();
    let mut a = 0;
    while !FACTORED && a < s.types {
        let blocks = count(a).div_ceil(SITES);
        if tile < blocks {
            break;
        }
        tile -= blocks;
        a += 1;
    }
    if a == s.types || (FACTORED && tile * SITES >= v.end - v.begin) {
        return;
    }

    // One warp produces descriptors for one center. Give both matrices
    // four floats of padding per column to spread shared memory traffic.
    let warp = thread::threadIdx_x() as usize / 32;
    let lane = warp::lane_id() as usize;
    let slot = tile * SITES + warp;
    let valid = slot < count(a);
    let row = if !valid {
        0
    } else if FACTORED {
        slot
    } else {
        p.order.get(a * (v.end - v.begin) + slot) as usize
    };
    static mut SCRATCH: SharedArray<f32, { SITES * (2 * (128 + 4) + 384) }> = SharedArray::UNINIT;
    // SAFETY: Each warp has one column in each matrix and a private
    // 16 x 24 moment table. All producers finish before the next phase.
    let inputs = Array::<f32>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) } as u64);
    let outputs = inputs.offset((W + 4) * SITES);
    let local = inputs.offset(warp * (W + 4));
    let moment = outputs.offset((W + 4) * SITES + warp * 384);
    let adjoint = p.mixed.adjoint.offset(row * s.na * s.nc);
    // Keep this decision uniform within the warp. Padding columns
    // have no owned row and must skip the count load.
    let direct = valid && !FACTORED && super::gram::available(s, p.active(row));
    if valid {
        if FACTORED {
            factored(p, row, lane, warp, local);
        } else {
            radial(v, p, row, lane, local);
        }
        if direct {
            super::gram::pass::<false>(p, row, lane, local, moment);
        } else {
            if s.nc == 24 {
                angular::<true, FACTORED>(p, row, lane, moment);
            } else {
                angular::<false, FACTORED>(p, row, lane, moment);
            }
            warp::sync_mask(u32::MAX);
            if lane < s.na && s.nc != 0 {
                bands::channel::<f32, false, 6>(
                    s,
                    lane,
                    moment.offset(lane * s.nc),
                    local,
                    adjoint.offset(lane),
                );
            }
        }
    }
    // This warp owns the whole column. Wait for radial and angular
    // writers before replacing descriptors with pairs of halves. For
    // an out-of-range descriptor the FP64 pass replaces the site,
    // including its contributions to all neighboring forces.
    warp::sync_mask(u32::MAX);
    let mut overflow = false;
    for j in 0..W / 32 {
        let t = lane + j * 32;
        let x = if valid && t < s.inputs {
            local.get(t)
        } else {
            0.
        };
        let bad = x.abs().to_bits() > LIMIT.to_bits();
        overflow |= bad;
        local.set(t, if bad { 0. } else { pack(x * INPUT) });
    }
    if warp::any_sync(u32::MAX, overflow) && lane == 0 {
        p.angles
            .set(row, super::refine::tag(p.active(row) as u32, true));
    }
    // One word of padding per column carries the row bits across the
    // change of warp ownership. A padded column has no readout address.
    // Device row counts fit in i32, leaving u32::MAX for the sentinel.
    if lane == 0 {
        local.set(W, f32::from_bits(if valid { row as u32 } else { u32::MAX }));
    }
    thread::sync_threads();
    if warp < W / 16 {
        layer::<W, false>(p, a, inputs, outputs, need);
    }
    thread::sync_threads();
    if warp < W / 16 && (W == 64 || warp * 16 < s.inputs) {
        layer::<W, true>(p, a, outputs, inputs, need);
    }
    thread::sync_threads();
    if valid {
        if FACTORED && lane.wrapping_sub(16) < s.br {
            mixed::radial_adjoint(p, row, local, lane - 16);
        } else if !FACTORED && lane < s.nr {
            p.mixed.dq.set(row * s.inputs + lane, local.get(lane));
        }
        if direct {
            super::gram::pass::<true>(p, row, lane, local, moment);
        } else if lane < s.na && s.nc != 0 {
            bands::channel::<f32, true, 6>(
                s,
                lane,
                moment.offset(lane * s.nc),
                local,
                adjoint.offset(lane),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_batch_widths_cover_the_padded_matrix_by_lane() {
        for width in [64, 128] {
            let mut offsets = Vec::new();
            for tile_row in (0..width).step_by(16) {
                for tile_col in (0..width).step_by(16) {
                    for half in [0, 8] {
                        for lane in 0..32 {
                            for i in [0, 8] {
                                for j in [0, 1] {
                                    let row = tile_row + lane / 4 + i;
                                    let col = tile_col + half + 2 * (lane % 4) + j;
                                    offsets.push(weight_index(width, row, col));
                                }
                            }
                        }
                    }
                }
            }
            assert!(offsets.into_iter().eq(0..width * width));
        }
    }
}
