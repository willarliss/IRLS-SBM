from __future__ import annotations

import warnings
from typing import Optional, Union

import networkx as nx
import numpy as np
from numpy import ndarray
from scipy.sparse import csr_array
from scipy.stats import bernoulli

from .misc import clog, solve, BaseSBM, EPS


def loglike(B: ndarray, M: ndarray, n: ndarray) -> float:
    L = M * clog(1 - np.exp(B)) - (n @ n.T - M) * B
    return L.sum() / n.sum() ** 2


def _fit(
    A,
    Z0,
    B0,
    alpha=0.0,
    gamma=0.9,
    track_scores=False,
    max_iter=100,
    min_iter=10,
    tol=0.01,
    seed=None,
):

    Z, B = Z0.copy(), B0.copy()
    n_nodes, k = Z.shape
    assert A.shape == (n_nodes, n_nodes)
    assert B.shape == (k, k)

    M = (Z.T @ (A @ Z)).toarray()
    n = Z.sum(0)[:, None]

    if track_scores:
        trace = [loglike(B, M, n)]
    else:
        trace = None

    Z_update = Z + np.random.default_rng(seed).uniform(-0.1, 0.1, Z.shape)

    converged = False
    for epoch in range(max_iter):

        ## Compute shared curvature ##
        ZB = Z @ B
        w_pre = 1 / (np.exp(B) - 1).clip(EPS, None)
        w_block = (w_pre * n.T).sum(1) / n_nodes
        w = w_block[Z.indices, None]
        ZBW = ZB * w

        P = (1 - np.exp(-B[Z.indices])).clip(EPS, None)
        AZ = (A @ Z).toarray()

        ## Compute hessian (shared Fisher info) and gradients ##
        hess = ZB.T @ ZBW
        grad = B.T @ (AZ / P - n.T).T

        ## Modify hessian with curvature regularization ##
        np.fill_diagonal(hess, hess.diagonal() + alpha)

        ## Perform Fisher scoring updates ##
        Z_update_old = Z_update.copy()
        Z_update = (1-gamma) * Z_update + gamma * solve(hess, grad).T

        ## Update partition ##
        Z.indices[:], Z.data[:] = Z_update.argmax(1), 1

        ## Recompute sufficient statistics ##
        M = (Z.T @ (A @ Z)).toarray()
        n = Z.sum(0)[:, None]

        ## Recompute structure matrix ##
        B = clog((n @ n.T) / (n @ n.T - M).clip(1, None))
        # B_new = clog((n @ n.T) / (n @ n.T - M).clip(1, None))
        # B = (1-gamma) * B + gamma * B_new

        ## Early stopping ##
        converged = np.linalg.norm(Z_update_old-Z_update, 'fro') < tol
        if epoch >= min_iter and converged:
            break

        if track_scores:
            trace.append(loglike(B, M, n))

    else:
        warnings.warn("Estimation did not converge.")

    return {
        "node_partition": Z,
        "block_probabilities": B,
        "likelihood_scores": np.array(trace) if track_scores else None,
    }


class BerPoSBM(BaseSBM):

    def __init__(self, graph: nx.Graph, n_communities: int, seed: Optional[int] = None):

        self.n_communities = n_communities
        self.seed = seed

        self.graph = None
        self.adjacency = None
        self.partition = None
        self.probabilities = None
        self.last_results = None

        self._validate_graph(graph)
        self._initialize_parameters()

    def _validate_graph(self, graph):

        if not isinstance(graph, nx.Graph):
            raise ValueError("`graph` input must be an instance of networkx.Graph.")

        self.graph = graph
        self.adjacency = nx.to_scipy_sparse_array(self.graph).astype(float)
        self.n_nodes = len(graph.nodes)

        if not ((self.adjacency.data == 0) | (self.adjacency.data == 1)).all():
            raise ValueError(
                "`adjacency` can only hold 0 or 1 for bernoulli likelihood."
            )

    def _validate_parameters(self, partition=None, probabilities=None):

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

        if probabilities is not None:
            if not isinstance(probabilities, ndarray):
                raise ValueError(
                    "`probabilities` input must be an instance of numpy.ndarray."
                )
            if probabilities.shape != (self.n_communities, self.n_communities):
                raise ValueError(
                    f"`probabilities` input shape must be [{self.n_communities}, {self.n_communities}]."
                )
            if ((probabilities < 0) | (probabilities > 1)).any():
                raise ValueError(
                    "`probabilities` input must be in [0,1] for bernoulli likelihood."
                )
            self.probabilities = probabilities.astype(float).copy()

    def _initialize_parameters(self):

        rng = np.random.default_rng(self.seed)
        labels = rng.choice(self.n_communities, size=self.n_nodes)
        rows = np.arange(self.n_nodes)
        data = np.ones(self.n_nodes)
        partition = csr_array((data, (rows, labels)), shape=(self.n_nodes, self.n_communities))
        self.partition = partition.astype(float)

        mutuals = (self.partition.T @ (self.adjacency @ self.partition)).toarray()
        sizes = self.partition.sum(0)[:, None]
        self.probabilities = mutuals / (sizes @ sizes.T).clip(1, None)

    def fit(
        self,
        *,
        alpha: float = 1e-4,
        gamma: float = 0.9,
        track_scores: bool = False,
        max_iter: int = 100,
        min_iter: int = 10,
        tol: float = 0.01,
    ) -> BerPoSBM:

        results = _fit(
            self.adjacency,
            self.partition,
            self.probabilities,
            alpha=alpha,
            gamma=gamma,
            track_scores=track_scores,
            max_iter=max_iter,
            min_iter=min_iter,
            tol=tol,
            seed=self.seed,
        )

        self.partition = results["node_partition"]
        self.probabilities = results["block_probabilities"]

        self.last_results = results

        return self

    def sample(
        self,
        selfloops: bool = True,
        create_using: Optional[Union[type, nx.Graph]] = None,
    ) -> Union[ndarray, nx.Graph]:

        probas = 1 - np.exp(-self.probabilities)
        edge_probas = self.partition @ probas @ self.partition.T
        if not selfloops:
            np.fill_diagonal(edge_probas, 0)

        distr = bernoulli(edge_probas)
        adjacency = distr.rvs()
        if create_using is None:
            return adjacency

        graph = nx.from_numpy_array(adjacency, create_using=create_using)

        return graph

    def reset_parameters(
        self,
        *,
        partition: Optional[csr_array] = None,
        probabilities: Optional[ndarray] = None,
    ) -> BerPoSBM:

        if (partition is None) and (probabilities is None):
            self._initialize_parameters()
        self._validate_parameters(partition, probabilities)
        return self

    def get_node_partition(self) -> ndarray:
        return self.partition.toarray().copy()

    def get_block_probabilities(self) -> ndarray:
        return self.probabilities.copy()
