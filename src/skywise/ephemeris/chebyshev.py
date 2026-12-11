"""Piecewise Chebyshev series: the one representation every table in a sky pack uses.

A table covers time in equal spans. Within a span, each component is a Chebyshev series in the span's
own time, scaled to x in [-1, 1]. Finding the span is one division, and evaluating it is a short
recurrence, so a lookup costs the same anywhere in the table.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ChebyshevTable:
    """Equal spans of Chebyshev coefficients over time (TT days from J2000.0).

    `coeffs` has shape (spans, components, terms): span i covers
    [start + i * span, start + (i + 1) * span).
    """

    start: float
    span: float
    coeffs: np.ndarray

    @property
    def end(self) -> float:
        return self.start + self.span * self.coeffs.shape[0]

    def __call__(self, t, rate: bool = False):
        """Values at TT days `t` (scalar or array), shape (*t.shape, components).

        With `rate`, also return the derivatives per day, from the same recurrence.
        """
        t = np.asarray(t, dtype=float)
        u = (t - self.start) / self.span
        index = np.floor(u).astype(np.intp)
        if index.size and (index.min() < 0 or index.max() >= self.coeffs.shape[0]):
            raise ValueError(f"time outside the table: {self.start:.1f} to {self.end:.1f} TT days from J2000")
        x = 2.0 * (u - index) - 1.0
        c = self.coeffs[index]  # (*t.shape, components, terms)
        basis, slopes = _basis(x, c.shape[-1], rate)
        values = (c @ basis[..., None])[..., 0]
        if not rate:
            return values
        return values, (c @ slopes[..., None])[..., 0] * (2.0 / self.span)


_TRIG_BELOW = 512  # instants: below this the closed form's few calls beat the recurrence's many


def _basis(x, terms: int, rate: bool):
    """T_k(x) for k < terms along a new last axis, and T'_k(x) with `rate`.

    Few instants use the closed form T_k(cos θ) = cos kθ, T'_k = k sin kθ / sin θ: a handful of
    array calls however many terms. Many instants use the recurrences, cheaper per element.
    """
    if x.size < _TRIG_BELOW:
        theta = np.arccos(np.clip(x, -1.0, 1.0))[..., None]
        k = np.arange(terms)
        t = np.cos(k * theta)
        if not rate:
            return t, None
        sin = np.sin(theta)
        edge = sin < 1e-7  # within 1e-14 of ±1: the limit, ±k²
        safe = np.where(edge, 1.0, sin)
        limit = k * k * np.where(theta < 1.0, 1.0, (-1.0) ** (k + 1))
        d = np.where(edge, limit, k * np.sin(k * theta) / safe)
        return t, d
    t = np.empty((*x.shape, terms))
    t[..., 0] = 1.0
    if terms > 1:
        t[..., 1] = x
    for k in range(2, terms):
        t[..., k] = 2.0 * x * t[..., k - 1] - t[..., k - 2]
    if not rate:
        return t, None
    d = np.empty_like(t)
    d[..., 0] = 0.0
    if terms > 1:
        d[..., 1] = 1.0
    for k in range(2, terms):
        d[..., k] = 2.0 * t[..., k - 1] + 2.0 * x * d[..., k - 1] - d[..., k - 2]
    return t, d
