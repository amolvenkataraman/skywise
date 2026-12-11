"""The search engine under every event: bracketed roots, and the times an angle crosses fixed steps.

Both work on many events at once: a year's tithis or sunrises are found together, every function
evaluated on arrays, which is what makes long ranges cheap.
"""

import numpy as np

DAY_TOLERANCE = 1e-8  # days, just under a millisecond
_MAX_PASSES = 60


def refine(f, a, b, fa, fb, tolerance: float = DAY_TOLERANCE) -> np.ndarray:
    """Roots of f in the brackets [a, b], whose end values `fa` and `fb` have opposite signs (or are 0).

    `f(t, i)` evaluates bracket i (an index array) at times t. The Illinois variant of regula falsi
    converges superlinearly on smooth functions and, like bisection, never leaves its bracket. Each
    pass evaluates only the brackets still open.
    """
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    fa, fb = np.array(fa, dtype=float), np.array(fb, dtype=float)
    if np.any(fa * fb > 0):
        raise ValueError("refine needs brackets whose ends have opposite signs")
    kept = np.zeros(a.shape, dtype=np.int8)  # the end kept on the last pass: -1 a, +1 b
    root = np.where(fa == 0, a, b)
    active = (fa != 0) & (fb != 0) & (b - a > tolerance)
    for _ in range(_MAX_PASSES):
        i = np.flatnonzero(active)
        if i.size == 0:
            break
        ai, bi, fai, fbi = a[i], b[i], fa[i], fb[i]
        c = (ai * fbi - bi * fai) / (fbi - fai)
        c = np.where((c > ai) & (c < bi), c, 0.5 * (ai + bi))
        fc = np.asarray(f(c, i), dtype=float)
        left = fai * fc < 0  # the root is in [a, c], so c replaces b
        # Illinois: when one end survives twice running, halve its value so the next step moves it
        fa[i] = np.where(left, np.where(kept[i] == -1, 0.5 * fai, fai), fc)
        fb[i] = np.where(left, fc, np.where(kept[i] == 1, 0.5 * fbi, fbi))
        a[i] = np.where(left, ai, c)
        b[i] = np.where(left, c, bi)
        kept[i] = np.where(left, -1, 1)
        root[i] = c
        active[i] = (fc != 0) & (b[i] - a[i] > tolerance)
    return root


def wrap(degrees):
    """Angles folded into [-180, 180)."""
    return (np.asarray(degrees) + 180.0) % 360.0 - 180.0


def crossings(value, start: float, end: float, step: float, max_rate: float, offset: float = 0.0,
              monotonic: bool = True):
    """When an angle crosses offset + k·step degrees between TT days `start` and `end`.

    `value(t)` gives the angle in degrees for an array of times, and `max_rate` bounds how fast it
    changes (degrees per day), which sets the sampling so that no crossing is skipped. Returns
    (times, k, direction): k numbers the step from `offset` (0 ≤ k < 360/step) and direction is +1
    or -1. An angle that is not `monotonic` can turn back; it is sampled at least daily, and two
    crossings of one step inside one sampling interval (only possible right at a standstill) can be
    missed.
    """
    if not 0 < step <= 180:
        raise ValueError("step must be in (0, 180] degrees")
    interval = 0.9 * step / max_rate
    if not monotonic:
        interval = min(interval, 1.0)
    t = np.linspace(start, end, max(2, int(np.ceil((end - start) / interval)) + 1))
    unwrapped = np.degrees(np.unwrap(np.radians(np.asarray(value(t)))))
    level = np.floor((unwrapped - offset) / step)
    changed = np.flatnonzero(level[1:] != level[:-1])
    direction = np.sign(level[changed + 1] - level[changed]).astype(int)
    target = offset + step * np.maximum(level[changed + 1], level[changed])
    roots = refine(
        lambda times, i: wrap(np.asarray(value(times)) - target[i]),
        t[changed], t[changed + 1],
        wrap(unwrapped[changed] - target), wrap(unwrapped[changed + 1] - target),
    )
    k = np.round((target - offset) / step).astype(int) % round(360.0 / step)
    return roots, k, direction


def extrema(value, start: float, end: float, step: float, maximum: bool = False, limit: float | None = None,
            tolerance: float = DAY_TOLERANCE) -> tuple[np.ndarray, np.ndarray]:
    """Local minima (or maxima) of `value(t)` between TT days `start` and `end`: (times, values).

    The function is sampled every `step` days, which must be short enough that no two extrema
    share three consecutive samples; each sampled dip is then refined to where the slope (a
    central difference) changes sign. With `limit`, dips whose samples stay above it (peaks below
    it, for maxima) are dropped before refining.
    """
    t = np.linspace(start, end, max(3, int(np.ceil((end - start) / step)) + 1))
    sign = -1.0 if maximum else 1.0
    v = sign * np.asarray(value(t))
    i = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:])) + 1
    if limit is not None:
        i = i[v[i] < sign * limit]
    if i.size == 0:
        return np.empty(0), np.empty(0)
    h = max(tolerance * 100.0, 1e-5)

    def slope(times, _=None):
        return np.asarray(value(times + h)) - np.asarray(value(times - h))

    a, b = t[i - 1], t[i + 1]
    fa, fb = sign * slope(a), sign * slope(b)
    ok = fa * fb <= 0
    roots = refine(lambda times, j: sign * slope(times), a[ok], b[ok], fa[ok], fb[ok], tolerance)
    return roots, np.asarray(value(roots))
