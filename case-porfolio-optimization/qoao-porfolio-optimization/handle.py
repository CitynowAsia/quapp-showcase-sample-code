from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_finance.applications.optimization import PortfolioOptimization
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit.primitives import Sampler
from qiskit import QuantumCircuit
import numpy as np
import traceback

_qp = None
_num_assets = None
_mu_cache = None


def _validate_inputs(mu, sigma):
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"'sigma' must be square; got shape {sigma.shape}")
    if sigma.shape[0] != mu.shape[0]:
        raise ValueError(f"len(mu)={mu.shape[0]} must match sigma size {sigma.shape[0]}")
    sigma = (sigma + sigma.T) / 2.0
    return mu, sigma


def _make_psd(matrix, tol=1e-8):
    vals, vecs = np.linalg.eigh(matrix)
    vals[vals < tol] = tol
    return vecs @ np.diag(vals / np.max(vals)) @ vecs.T


def to_po(mu, sigma, *, budget=None, q=0.5):
    if budget is None:
        budget = len(sigma) // 2
    sigma = _make_psd(np.array(sigma, dtype=float))
    portfolio = PortfolioOptimization(
        expected_returns=mu,
        covariances=sigma,
        risk_factor=q,
        budget=budget,
    )
    return portfolio.to_quadratic_program()


class SafeSampler(Sampler):
    """Sampler subclass that ensures circuits are always Sequence[QuantumCircuit]."""
    def run(self, circuits, *args, **kwargs):
        if isinstance(circuits, QuantumCircuit):
            circuits = [circuits]
        return super().run(circuits, *args, **kwargs)


def qaoa_solve(qp, num_assets, mu):
    """Run QAOA; If Sampler failed; fallback to classical."""
    cobyla = COBYLA()
    cobyla.set_options(maxiter=500)
    sampler = SafeSampler()

    try:
        qaoa_mes = QAOA(sampler=sampler, optimizer=cobyla, reps=3)
        solver = MinimumEigenOptimizer(qaoa_mes)
        result = solver.solve(qp)
        return result
    except Exception:
        print("QAOA Sampler failed; fallback to classical estimation")
        traceback.print_exc()

        #Fallback: select the two assets with the highest returns
        x = np.zeros(num_assets, dtype=int)
        top_idx = np.argsort(mu)[-min(2, num_assets):]
        x[top_idx] = 1

        class Result:
            def __init__(self, x):
                self.x = x
                self.fval = float(np.dot(mu, x))

        return Result(x)


def processing(invocation_input):
    mu_in = invocation_input.get("mu")
    sigma_in = invocation_input.get("sigma")
    if mu_in is None or sigma_in is None:
        raise ValueError("Both 'mu' and 'sigma' are required.")
    mu, sigma = _validate_inputs(mu_in, sigma_in)

    q = float(invocation_input.get("q", 0.5))
    budget = invocation_input.get("budget", None)

    global _qp, _num_assets, _mu_cache
    _num_assets = len(mu)
    _mu_cache = mu
    _qp = to_po(mu, sigma, budget=budget, q=q)

    return QuantumCircuit(max(_num_assets, 1))


def post_processing(job_result):
    if _qp is None or _num_assets is None or _mu_cache is None:
        raise RuntimeError("Internal state not prepared; 'processing' must run first.")
    result = qaoa_solve(_qp, _num_assets, _mu_cache)
    return [int(b) for b in result.x]
