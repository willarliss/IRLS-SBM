from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import numpy.linalg as nla
import scipy.linalg as sla
from numpy import ndarray
from scipy.sparse import csr_array
from scipy.spatial.distance import cdist
from scipy.stats import bernoulli, poisson, norm

EPS = 1e-8


class BaseSBM:
    def __init__(self, graph):
        pass


def clog(x: ndarray) -> ndarray:
    """Computes the clipped natural logarithm.

    Parameters:
    -----------
    x : array-like
        Input values.

    Returns:
    --------
    ndarray
        Clipped logarithm of input.
    """
    return np.log(np.clip(x, EPS, None))


def solve(A: ndarray, b: ndarray, *, min_scipy_size: int = 20) -> ndarray:
    """Solves a linear system using Cholesky or standard solver.

    Parameters:
    -----------
    A : ndarray
        Coefficient matrix.
    b : ndarray
        Right-hand side.
    min_scipy_size : int, default=20
        Minimum size to use scipy solver.

    Returns:
    --------
    x : ndarray
        Solution to the system.
    """
    if A.shape[0] < min_scipy_size:
        x = nla.solve(A, b)
    else:
        try:
            L = sla.cho_factor(A, check_finite=False)
            x = sla.cho_solve(L, b, check_finite=False)
        except sla.LinAlgError:
            x = nla.solve(A, b)
    return x
