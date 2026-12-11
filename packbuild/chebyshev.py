"""Fitting functions of time with the piecewise Chebyshev tables the runtime reads."""

import numpy as np

from skywise.ephemeris.chebyshev import ChebyshevTable


def nodes(terms: int) -> np.ndarray:
    """Chebyshev nodes of the first kind in [-1, 1], where an interpolant is near-minimax."""
    return np.cos(np.pi * (np.arange(terms) + 0.5) / terms)


def fit(function, start: float, span: float, spans: int, terms: int) -> ChebyshevTable:
    """Interpolate `function(t) -> (len(t), components)` at each span's Chebyshev nodes."""
    x = nodes(terms)
    t = start + span * (np.arange(spans)[:, None] + (x[None, :] + 1.0) / 2.0)
    values = np.asarray(function(t.ravel()))
    values = values.reshape(spans, terms, -1).transpose(0, 2, 1)  # (spans, components, nodes)
    basis = np.cos(np.pi * np.outer(np.arange(terms), np.arange(terms) + 0.5) / terms)  # (k, j)
    coeffs = values @ basis.T * (2.0 / terms)
    coeffs[..., 0] /= 2.0
    return ChebyshevTable(start, span, np.ascontiguousarray(coeffs))


def worst_error(table: ChebyshevTable, function, samples_per_span: int = 7, seed: int = 0) -> float:
    """Largest distance between the table and `function` over random times in every span."""
    rng = np.random.default_rng(seed)
    spans = table.coeffs.shape[0]
    t = table.start + table.span * (np.arange(spans)[:, None] + rng.random((spans, samples_per_span)))
    t = t.ravel()
    return float(np.linalg.norm(table(t) - np.asarray(function(t)), axis=-1).max())
