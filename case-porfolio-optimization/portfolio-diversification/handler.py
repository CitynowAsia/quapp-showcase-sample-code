import math
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import Sampler
from qiskit_algorithms import NumPyMinimumEigensolver, QAOA, SamplingVQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit_finance.applications.optimization import PortfolioDiversification
from qiskit_optimization.algorithms import MinimumEigenOptimizer

_solution = None
_num_qubits = None

def processing(invocation_input):
    """
    input:
      {
        "q": <int>,               # number of clusters
        "data": [[...], ...],     # list of n time series
        "option": "numpy_eigen_solver" | "cplex" | "qaoa" | "vqe"
      }
    """
    q = int(invocation_input["q"])
    data = np.asarray(invocation_input["data"], dtype=float)
    option = invocation_input["option"]

    n = data.shape[0]
    rho = get_rho_matrix(n, data)

    pdf = PortfolioDiversification(similarity_matrix=rho, num_assets=n, num_clusters=q)
    qp = pdf.to_quadratic_program()
    num_qubits = qp.get_num_vars() 
    if num_qubits <= 0:
        num_qubits = max(n, 1)

    global _solution, _num_qubits
    _num_qubits = num_qubits
    _solution = {}

    if option == "numpy_eigen_solver":
        exact_mes = NumPyMinimumEigensolver()
        solver = MinimumEigenOptimizer(exact_mes)
        result = solver.solve(qp)
        assets, cost = _decode_result(result, qp)
        _solution = {"assets": assets, "cost": cost}

    elif option == "cplex":
        try:
            classical = ClassicalOptimizer(rho, n, q)
            assets_vec, cost = classical.cplex_solution()
            _solution = {"assets": assets_vec.astype(int).tolist(), "cost": float(cost)}
        except ModuleNotFoundError:
            raise RuntimeError("cplex not installed. Please add 'cplex' to requirements or choose another option.")

    elif option == "qaoa":
        cobyla = COBYLA()
        cobyla.set_options(maxiter=250)
        qaoa_mes = QAOA(sampler=Sampler(), optimizer=cobyla, reps=3)
        solver = MinimumEigenOptimizer(qaoa_mes)
        result = solver.solve(qp)
        assets, cost = _decode_result(result, qp)
        _solution = {"assets": assets, "cost": cost}

    elif option == "vqe":
        cobyla = COBYLA()
        cobyla.set_options(maxiter=250)
        ansatz = TwoLocal(num_qubits, "ry", "cz", reps=5, entanglement="full")
        vqe_mes = SamplingVQE(sampler=Sampler(), ansatz=ansatz, optimizer=cobyla)
        solver = MinimumEigenOptimizer(vqe_mes)
        result = solver.solve(qp)
        assets, cost = _decode_result(result, qp)
        _solution = {"assets": assets, "cost": cost}

    else:
        raise ValueError(f"Unknown option: {option}")

    qc = QuantumCircuit(num_qubits)
    qc.metadata = qc.metadata or {}
    qc.metadata["qubit_number"] = num_qubits
    qc.metadata["problem"] = "portfolio_diversification"
    qc.metadata["num_assets"] = n
    qc.metadata["num_clusters"] = q
    return qc


def post_processing(job_result):
    if _solution is None:
        raise RuntimeError("No solution prepared; 'processing' must run first.")
    return _solution


def get_rho_matrix(n: int, data: np.ndarray) -> np.ndarray:
    """Pairwise similarity bằng 1/DTW distance (FastDTW)."""
    import fastdtw
    rho = np.zeros((n, n), dtype=float)
    for i in range(n):
        rho[i, i] = 1.0
        for j in range(i + 1, n):
            dist, _ = fastdtw.fastdtw(data[i], data[j])
            sim = 1.0 / (dist if dist != 0 else 1e-12)
            rho[i, j] = sim
            rho[j, i] = sim
    return rho


class ClassicalOptimizer:
    def __init__(self, rho, n, q):
        self.rho = rho
        self.n = n
        self.q = q

    def compute_allowed_combinations(self):
        f = math.factorial
        return int(f(self.n) / f(self.q) / f(self.n - self.q))

    def cplex_solution(self):
        import cplex
        my_obj = list(self.rho.reshape(1, self.n ** 2)[0]) + [0.0 for _ in range(0, self.n)]
        my_ub = [1 for _ in range(0, self.n ** 2 + self.n)]
        my_lb = [0 for _ in range(0, self.n ** 2 + self.n)]
        my_ctype = "".join(["I" for _ in range(0, self.n ** 2 + self.n)])

        my_rhs = ([self.q]
                  + [1 for _ in range(0, self.n)]
                  + [0 for _ in range(0, self.n)]
                  + [0.1 for _ in range(0, self.n ** 2)])
        my_sense = ("".join(["E" for _ in range(0, 1 + self.n)])
                    + "".join(["E" for _ in range(0, self.n)])
                    + "".join(["L" for _ in range(0, self.n ** 2)]))

        my_prob = cplex.Cplex()
        self.populate_by_row(my_prob, my_obj, my_ub, my_lb, my_ctype, my_sense, my_rhs)
        my_prob.solve()
        x = np.array(my_prob.solution.get_values())
        cost = my_prob.solution.get_objective_value()
        return x, cost

    def populate_by_row(self, prob, my_obj, my_ub, my_lb, my_ctype, my_sense, my_rhs):
        prob.objective.set_sense(prob.objective.sense.minimize)
        prob.variables.add(obj=my_obj, lb=my_lb, ub=my_ub, types=my_ctype)
        prob.set_log_stream(None); prob.set_error_stream(None)
        prob.set_warning_stream(None); prob.set_results_stream(None)

        rows = []
        col = [x for x in range(self.n ** 2, self.n ** 2 + self.n)]
        coef = [1 for _ in range(0, self.n)]
        rows.append([col, coef])

        for ii in range(self.n):
            col = [x for x in range(0 + self.n * ii, self.n + self.n * ii)]
            coef = [1 for _ in range(0, self.n)]
            rows.append([col, coef])

        for ii in range(self.n):
            col = [ii * self.n + ii, self.n ** 2 + ii]
            coef = [1, -1]
            rows.append([col, coef])

        for ii in range(self.n):
            for jj in range(self.n):
                col = [ii * self.n + jj, self.n ** 2 + jj]
                coef = [1, -1]
                rows.append([col, coef])

        prob.linear_constraints.add(lin_expr=rows, senses=my_sense, rhs=my_rhs)


def _decode_result(result, qp):
    quantum_solution = 1 - result.x
    ground_level = qp.objective.evaluate(result.x)
    return [int(v) for v in np.asarray(quantum_solution).ravel().tolist()], float(ground_level)
