from __future__ import annotations

import warnings
from typing import Optional, Union

import networkx as nx
import numpy as np
from numpy import ndarray
from scipy.sparse import csr_array
from scipy.stats import poisson

from .misc import clog, solve, BaseSBM, EPS


def loglike(B: ndarray, c : ndarray, M: ndarray, n: ndarray, d: ndarray) -> float:
    L = M * clog(B) - (n @ n.T) * B
    ll = L.sum() + 2 * (d * clog(c)).sum()
    return ll / n.sum() ** 2


def _fit(
    A,
    Z0,
    B0,
    c0,
    alpha=1e-4,
    track_scores=False,
    max_iter=100,
    min_iter=10,
    tol=0.01,
):

    Z, B, c = Z0.copy(), B0.copy(), c0.copy()
    n_nodes, k = Z.shape
    assert A.shape == (n_nodes, n_nodes)
    assert B.shape == (k, k)

    d = ((A.sum(1) + A.sum(0)) / 2.0)[:, None]
    M = (Z.T @ (A @ Z)).toarray()
    n = Z.sum(0)[:, None]

    if track_scores:
        trace = [loglike(B, c, M, n, d)]
    else:
        trace = None

    converged = False
    for epoch in range(max_iter):

        ## Compute shared curvature ##
        ZBc = (Z @ B) * c
        s = np.bincount(Z.indices, weights=1/c.ravel(), minlength=k)[:, None]
        w_pre = 1 / B.clip(EPS, None)
        w_block = (w_pre * s.T).sum(1) / n_nodes
        w = w_block[Z.indices, None] / c
        ZBcW = ZBc * w

        ## Compute hessian (shared Fisher info) and gradients ##
        hess = ZBc.T @ ZBcW
        grad = ((A.T @ ZBcW) / c).T

        ## Modify hessian with curvature regularization ##
        np.fill_diagonal(hess, hess.diagonal() + alpha)

        ## Perform Fisher scoring updates ##
        Z_update = solve(hess, grad).T

        ## Update partition ##
        index = Z_update.argmax(1)
        converged = (Z.indices != index).mean() < tol
        Z.indices[:], Z.data[:] = index, 1

        ## Recompute sufficient statistics ##
        M = (Z.T @ (A @ Z)).toarray()
        n = Z.sum(0)[:, None]

        ## Recompute structure matrix ##
        B = M / (n @ n.T).clip(1, None)
        ## Recompute degree correction vector ##
        c = d / (Z @ (Z.T @ d)).clip(1, None) * (Z @ n)

        ## Early stopping ##
        if epoch >= min_iter and converged:
            break

        if track_scores:
            trace.append(loglike(B, c, M, n, d))

    else:
        warnings.warn("Estimation did not converge.")

    return {
        "node_partition": Z,
        "block_rates": B,
        "degree_correction": c,
        "likelihood_scores": np.array(trace) if track_scores else None,
    }


class DCSBM(BaseSBM):

    def __init__(self, graph: nx.Graph, n_communities: int, seed: Optional[int] = None):

        self.n_communities = n_communities
        self.seed = seed

        self.graph = None
        self.adjacency = None
        self.partition = None
        self.rates = None
        self.last_results = None

        self._validate_graph(graph)
        self._initialize_parameters()

    def _validate_graph(self, graph):

        if not isinstance(graph, nx.Graph):
            raise ValueError("`graph` input must be an instance of networkx.Graph.")

        self.graph = graph
        self.adjacency = nx.to_scipy_sparse_array(self.graph).astype(float)
        self.n_nodes = len(graph.nodes)

        if not (
            (self.adjacency.data >= 0).all()
            and (self.adjacency.data == self.adjacency.data.round()).all()
        ):
            raise ValueError(
                "`adjacency` can only hold non-negative integers for poisson likelihood."
            )

    def _validate_parameters(self, partition=None, rates=None, correction=None):

        if partition is not None:
            if not isinstance(partition, csr_array):
                raise ValueError(
                    "`partition` input must be an instance of scipy.sparse.csr_array."
                )
            if partition.shape != (self.n_nodes, self.n_communities):
                raise ValueError(
                    f"`partition` input shape must be [{self.n_nodes}, {self.n_communities}]."
                )
            if (partition.data != 1).any():
                raise ValueError(
                    "`partition` input must be all 0 or 1."
                )
            self.partition = partition.astype(float).copy()

        if rates is not None:
            if not isinstance(rates, ndarray):
                raise ValueError(
                    "`rates` input must be an instance of numpy.ndarray."
                )
            if rates.shape != (self.n_communities, self.n_communities):
                raise ValueError(
                    f"`rates` input shape must be [{self.n_communities}, {self.n_communities}]."
                )
            if (rates < 0).any():
                raise ValueError(
                    "`rates` input must be non-negative for poisson likelihood."
                )
            self.rates = rates.astype(float).copy()

        if correction is not None:
            if self.degree_corrected:
                if not isinstance(correction, ndarray):
                    raise ValueError(
                        "`correction` input must be an instance of numpy.ndarray."
                    )
                if correction.shape != (self.n_nodes, 1):
                    raise ValueError(
                        f"`correction` input shape must be [{self.n_nodes}, 1]."
                    )
                if (correction < 0).any():
                    raise ValueError("`correction` input must be non-negative.")
                self.correction = correction.astype(float).copy()

    def _initialize_parameters(self):

        rng = np.random.default_rng(self.seed)
        labels = rng.choice(self.n_communities, size=self.n_nodes)
        rows = np.arange(self.n_nodes)
        data = np.ones(self.n_nodes)
        partition = csr_array((data, (rows, labels)), shape=(self.n_nodes, self.n_communities))
        self.partition = partition.astype(float)

        mutuals = (self.partition.T @ (self.adjacency @ self.partition)).toarray()
        sizes = self.partition.sum(0)[:, None]
        self.rates = mutuals / (sizes @ sizes.T).clip(1, None)

        degrees = ((self.adjacency.sum(1) + self.adjacency.sum(0)) / 2.0)[:, None]
        correction = degrees / (self.partition @ self.partition.T @ degrees).clip(
            1, None
        )
        self.correction = correction * (self.partition @ sizes)

    def fit(
        self,
        *,
        alpha: float = 1e-4,
        track_scores: bool = False,
        max_iter: int = 100,
        min_iter: int = 10,
        tol: float = 0.01,
    ) -> DCSBM:

        results = _fit(
            self.adjacency,
            self.partition,
            self.rates,
            self.correction,
            alpha=alpha,
            track_scores=track_scores,
            max_iter=max_iter,
            min_iter=min_iter,
            tol=tol,
        )

        self.partition = results["node_partition"]
        self.rates = results["block_rates"]
        self.correction = results["degree_correction"]

        self.last_results = results

        return self

    def sample(
        self,
        selfloops: bool = True,
        create_using: Optional[Union[type, nx.Graph]] = None,
    ) -> Union[ndarray, nx.Graph]:

        edge_rates = self.partition @ self.rates @ self.partition.T
        edge_probas *= self.correction @ self.correction.T
        if not selfloops:
            np.fill_diagonal(edge_rates, 0)

        distr = poisson(edge_rates)
        adjacency = distr.rvs()
        if create_using is None:
            return adjacency

        graph = nx.from_numpy_array(adjacency, create_using=create_using)

        return graph

    def reset_parameters(
        self,
        *,
        partition: Optional[csr_array] = None,
        rates: Optional[ndarray] = None,
        correction: Optional[ndarray] = None,
    ) -> DCSBM:

        if (partition is None) and (rates is None) and (correction is None):
            self._initialize_parameters()
        self._validate_parameters(partition, rates, correction)
        return self

    def get_node_partition(self) -> ndarray:
        return self.partition.toarray().copy()

    def get_block_rates(self) -> ndarray:
        return self.rates.copy()

    def get_degree_correction(self) -> ndarray:
        return self.correction.flatten().copy()

