"""Rotation matrices and vectors as stacked numpy arrays: matrices (..., 3, 3), vectors (..., 3).

Rotations follow the SOFA convention: `rotation(axis, a)` turns the frame, not the vector, by `a`
radians anticlockwise about the axis, so a vector's coordinates turn by -a.
"""

import numpy as np


def rotation(axis: int, angle) -> np.ndarray:
    angle = np.asarray(angle, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    m = np.zeros((*angle.shape, 3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[..., axis, axis] = 1.0
    m[..., i, i] = c
    m[..., j, j] = c
    m[..., i, j] = s
    m[..., j, i] = -s
    return m


def apply(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """m v for stacks of matrices and vectors (broadcasting over the leading axes)."""
    return (m @ v[..., None])[..., 0]


def apply_inverse(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """mᵀ v: the inverse of a rotation applied to v."""
    return (np.swapaxes(m, -1, -2) @ v[..., None])[..., 0]


def spherical(v: np.ndarray):
    """(longitude, latitude, length) of vectors (..., 3); angles in radians, longitude in [0, 2π)."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    rho = np.hypot(x, y)
    return np.arctan2(y, x) % (2.0 * np.pi), np.arctan2(z, rho), np.sqrt(rho * rho + z * z)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)
