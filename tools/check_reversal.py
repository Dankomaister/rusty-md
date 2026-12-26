"""Conditioning and high-precision reversal of the 3,000-atom NHC transient.

This standalone check needs only Python's standard library. The gas has no
forces. Its collective state is (log(T / T_target), z1, z2, z3, z4) with
z_i = tau * friction_i. The chain coordinates do not affect these equations.
"""
from decimal import Decimal as D, localcontext
from fractions import Fraction
from itertools import combinations_with_replacement, groupby
import math


G = 9000
PERTURBATION = D('1e-210')
# Four independent weights of the palindrome in src/thermostat.rs.
COEFFICIENTS = ('0.09536904705067714', '0.45997785660778095',
                '0.25758503240969804', '-0.16542855742727933')


def check_order():
    """Compare every word of the split to exp(A+B) using exact rationals."""
    # First reproduce the binary64 weights, including the two derived ones.
    a, b, d, e = map(float, COEFFICIENTS)
    c, f = 0.5-(a+b), 1-2*(d+e)
    weights = list(map(Fraction, (a, d, b, e, c, f, c, e, b, d, a)))
    peak = Fraction()
    for degree in range(1, 6):
        sums = {}
        # Pick an ordered sequence of stage indices. If an exponential
        # contributes k letters, its Taylor coefficient is weight^k/k!.
        for indices in combinations_with_replacement(range(len(weights)), degree):
            term = Fraction(1)
            for stage, group in groupby(indices):
                k = len(list(group))
                term *= weights[stage]**k / math.factorial(k)
            word = ''.join('AB'[i % 2] for i in indices)
            sums[word] = sums.get(word, 0) + term
        assert len(sums) == 2**degree
        errors = [value - Fraction(1, math.factorial(degree)) for value in sums.values()]
        if degree < 5:
            peak = max(peak, *map(abs, errors))
    norm = math.sqrt(sum(x*x for x in errors))
    print(f"Order 1–4 peak error {float(peak):.4e}, order 5 residual norm {norm:.6e}")
    assert peak < 4e-16 and norm < 0.001


def rhs(x):
    u, a, b, c, d = x[:5]
    y = [-2*a, math.expm1(u) - a*b, G*a*a - 1 - b*c, b*b - 1 - c*d, c*c - 1]
    # The Jacobian F of the forward flow satisfies F' = J F where J
    # differentiates the five right hand sides above. Integrate the
    # rows of M = F^-1 using M' = -M J, without inverting a matrix.
    # Also track log(det(M)), whose derivative is -trace(J).
    y.append(b + c + d)
    for i in range(6, 31, 5):
        p, q, r, s, t = x[i:i+5]
        y.extend([-q*math.exp(u), 2*p + b*q - 2*G*a*r, a*q + c*r - 2*b*s,
                  b*r + d*s - 2*c*t, c*s])
    return y


def amplification(per_fs):
    """RK4 from 0 to 100 fs for tau = 10 fs. x[6:] starts as the identity."""
    x = [math.log(.25), 0., 0., 0., 0., 0.] + [float(i % 6 == 0) for i in range(25)]
    h = .1 / per_fs
    result = []
    for fs in range(1, 101):
        for _ in range(per_fs):
            a = rhs(x)
            b = rhs([u + h*v/2 for u, v in zip(x, a)])
            c = rhs([u + h*v/2 for u, v in zip(x, b)])
            d = rhs([u + h*v for u, v in zip(x, c)])
            x = [u + h*(p + 2*q + 2*r + s)/6 for u, p, q, r, s in zip(x, a, b, c, d)]
        if fs in (1, 5, 10, 15, 20, 50, 100):
            rows = [x[i:i+5] for i in range(6, 31, 5)]
            dominant = max(rows, key=lambda row: sum(map(abs, row)))
            norm = sum(map(abs, dominant))
            # The spectral radius is at least det(M)^(1/5).
            lower = x[5] / (5 * math.log(10.))
            assert math.log10(norm) >= lower
            result.append((fs, 300 * math.exp(x[0]), lower, math.log10(norm)))
    # This sign pattern attains the induced infinity norm.
    return result, [1 if v >= 0 else -1 for v in dominant]


def linear(u, drive, friction, h):
    """Solve u' = drive - friction*u over a fixed interval h."""
    x = -friction*h
    if abs(x) > D('1e-12'):
        factor = x.exp()
        return u*factor - drive*(factor - 1)/friction
    # Series for (exp(x)-1)/x near zero, including exact zero friction.
    ratio = term = D(1)
    n = 1
    while True:
        n += 1
        term *= x/n
        if ratio + term == ratio:
            return u + h*(drive - friction*u)*ratio
        ratio += term


def reverse(digits, perturb=None):
    """Repeat the symmetric split using decimal exponentials and no MD code."""
    with localcontext() as ctx:
        ctx.prec = digits
        # Derive the remaining weights from consistency in this precision.
        a, b, d, e = map(D, COEFFICIENTS)
        c, f = D('0.5')-a-b, 1-2*(d+e)
        # dt = 1 fs and tau = 10 fs. Four subcycles in each half-step.
        stages = [(i/80, j/80) for i, j in zip((a, b, c, c, b, a), (d, e, f, e, d, D(0)))]
        k = D('0.25')
        r, s, t, u = [D(0)]*4
        eta = [D(0)]*4
        for direction in (1, -1):
            for _ in range(100 * 8):
                for h, j in stages:
                    s = linear(s, G*r*r - 1, t, h)
                    u += h*(t*t - 1)
                    k *= (-2*h*r).exp()
                    eta[0] += h*r
                    eta[2] += h*t
                    if j:
                        r = linear(r, k - 1, s, j)
                        t = linear(t, s*s - 1, u, j)
                        eta[1] += j*s
                        eta[3] += j*u
            if direction == 1:
                temperature = 300*k
                if perturb is not None:
                    du, dr, ds, dt, dv = [i*PERTURBATION for i in perturb]
                    k *= du.exp()
                    r, s, t, u = r+dr, s+ds, t+dt, u+dv
                r, s, t, u = -r, -s, -t, -u
        distance = max(map(abs, [(4*k).ln(), r, s, t, u]))
        return temperature, max(distance, *map(abs, eta)), distance


def main():
    check_order()
    coarse, _ = amplification(256)
    fine, signs = amplification(512)
    print("fs        T (K)         log10 det(M)/5     log10 ||M||_inf")
    for x, y in zip(coarse, fine, strict=True):
        fs, temp, lower, norm = y
        assert abs(temp - x[1]) < 1e-8 and abs(norm - x[3]) < 1e-6
        print(f"{fs:3}  {temp:15.10f} {lower:14.6f} {norm:18.6f}", flush=True)
    assert abs(fine[-1][1] - 212.553780657) < 1e-9
    for digits in [220, 244]:
        temp, error, _ = reverse(digits)
        print(f"{digits} digits, 100 fs split T = {temp:.12f}, reversal error = {error:.3e}",
              flush=True)
        assert abs(temp - D('212.553779704')) < D('1e-8')
        assert error < D(10) ** (200-digits)
    # Direct perturbation of a separately integrated endpoint. The
    # finite step size can slightly change the amplification exponent.
    _, _, distance = reverse(244, signs)
    gain = math.log10(distance / PERTURBATION)
    print(f"Perturbed split log10 gain = {gain:.6f}")
    assert abs(gain - fine[-1][-1]) < 0.01


if __name__ == "__main__":
    main()
