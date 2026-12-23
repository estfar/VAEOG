from copy import deepcopy
import numpy as np
from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.core.mating import Mating
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.bounds_repair import BoundsRepair
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


class WeightedSubproblem(Problem):
  """Transforms an n-variable MOP into a gamma-variable weight optimization problem
    around a fixed reference decision vector x0."""

  def __init__(
      self,
      base_problem: Problem,
      x0: np.ndarray,
      groups: list[np.ndarray],
      w_bounds: tuple[float, float] = (0.0, 2.0),
  ):
    self.base_problem = base_problem
    self.x0 = np.asarray(x0, dtype=np.float64).copy()
    self.groups = groups
    n_groups = len(groups)

    self.var_to_group = np.empty(base_problem.n_var, dtype=np.int64)
    for g_idx, g_vars in enumerate(groups):
      self.var_to_group[g_vars] = g_idx

    xl = np.full(n_groups, w_bounds[0], dtype=np.float64)
    xu = np.full(n_groups, w_bounds[1], dtype=np.float64)

    super().__init__(
        n_var=n_groups,
        n_obj=base_problem.n_obj,
        n_ieq_constr=base_problem.n_ieq_constr,
        xl=xl,
        xu=xu,
        vtype=np.float64,
    )

  def decode_weights(self, W: np.ndarray) -> np.ndarray:
    """Map weight matrix W of shape (K, n_groups) -> X of shape (K, n_var)."""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    expanded_w = W[:, self.var_to_group]
    X = expanded_w * self.x0[None, :]

    if self.base_problem.xl is not None:
      X = np.maximum(X, self.base_problem.xl[None, :])
    if self.base_problem.xu is not None:
      X = np.minimum(X, self.base_problem.xu[None, :])
    return X

  def _evaluate(self, W, out, *args, **kwargs):
    X = self.decode_weights(W)
    pop_eval = self.base_problem.evaluate(X, return_as_dictionary=True)
    out["F"] = pop_eval["F"]
    if "G" in pop_eval and pop_eval["G"] is not None:
      out["G"] = pop_eval["G"]


def make_contiguous_groups(n_var: int, n_groups: int) -> list[np.ndarray]:
  """Split [0, ..., n_var - 1] into `n_groups` contiguous index groups."""
  n_groups = max(1, min(n_groups, n_var))
  return [
      np.asarray(g, dtype=np.int64)
      for g in np.array_split(np.arange(n_var), n_groups)
  ]


class WOF(GeneticAlgorithm):
  """Weighted Optimization Framework (WOF) implemented as a pymoo GeneticAlgorithm."""

  def __init__(
      self,
      base_solver: GeneticAlgorithm | None = None,
      sub_solver_factory=None,
      n_groups: int = 10,
      n_ref: int = 3,
      wof_period: int = 10,
      sub_n_gen: int = 10,
      sub_pop_size: int = 20,
      w_bounds: tuple[float, float] = (0.0, 2.0),
      **kwargs,
  ):
    default_base = NSGA2(pop_size=100)
    self.base_solver = base_solver if base_solver is not None else default_base
    pop_size = getattr(self.base_solver, "pop_size", 100)
    self.tournament_type = getattr(
        self.base_solver, "tournament_type", "comp_by_rank_and_crowding"
    )

    sampling = getattr(self.base_solver, "sampling", None)
    if sampling is None:
      sampling = FloatRandomSampling()

    mating = getattr(self.base_solver, "mating", None)
    survival = getattr(self.base_solver, "survival", None)
    eliminate_duplicates = getattr(
        self.base_solver, "eliminate_duplicates", True
    )

    super().__init__(
        pop_size=pop_size,
        sampling=sampling,
        mating=mating,
        survival=survival,
        eliminate_duplicates=eliminate_duplicates,
        **kwargs,
    )

    if self.mating is None:
      self.mating = Mating(
          selection=TournamentSelection(func_comp=binary_tournament),
          crossover=SBX(prob=0.9, eta=15),
          mutation=PM(eta=20),
          repair=BoundsRepair(),
          eliminate_duplicates=eliminate_duplicates,
      )

    self.sub_solver_factory = (
        sub_solver_factory
        if sub_solver_factory is not None
        else (lambda: NSGA2(pop_size=sub_pop_size))
    )
    self.n_groups = n_groups
    self.n_ref = n_ref
    self.wof_period = wof_period
    self.sub_n_gen = sub_n_gen
    self.w_bounds = w_bounds

  def _setup(self, problem, **kwargs):
    super()._setup(problem, **kwargs)
    self.base_solver.problem = problem
    self.base_solver.evaluator = self.evaluator

  def _initialize_advance(self, infills=None, **kwargs):
    if infills is not None and len(infills) > 0:
      if self.survival is not None:
        self.pop = self.survival.do(
            self.problem, infills, n_survive=len(infills)
        )
      else:
        self.pop = infills
      self._update_opt()

  def _infill(self):
    if self.pop is None or len(self.pop) == 0:
      return Population.empty()
    off = self.mating.do(
        self.problem,
        self.pop,
        n_offsprings=self.pop_size,
        algorithm=self,
    )
    return off if off is not None else Population.empty()

  def _select_reference_solutions(self, pop: Population) -> list[np.ndarray]:
    """Select up to `n_ref` diverse solutions from the first non-dominated front."""
    if pop is None or len(pop) == 0:
      return []

    F = pop.get("F")
    X = pop.get("X")
    fronts = NonDominatedSorting().do(F, only_non_dominated_front=True)
    nd_X = X[fronts]

    if len(nd_X) <= self.n_ref:
      return [nd_X[i].copy() for i in range(len(nd_X))]

    nd_F = F[fronts]
    chosen = [0]
    while len(chosen) < self.n_ref:
      dists = np.min(
          np.linalg.norm(nd_F[:, None, :] - nd_F[chosen][None, :, :], axis=2),
          axis=1,
      )
      dists[chosen] = -1.0
      chosen.append(int(np.argmax(dists)))
    return [nd_X[idx].copy() for idx in chosen]

  def _run_weighting_phase(self):
    """Optimize reduced-dimension weight vectors for `n_ref` reference solutions."""
    if self.pop is None or len(self.pop) == 0:
      return

    groups = make_contiguous_groups(self.problem.n_var, self.n_groups)
    ref_xs = self._select_reference_solutions(self.pop)
    new_pops = []

    for x0 in ref_xs:
      sub_prob = WeightedSubproblem(
          base_problem=self.problem,
          x0=x0,
          groups=groups,
          w_bounds=self.w_bounds,
      )
      sub_alg = deepcopy(self.sub_solver_factory())
      sub_res = minimize(
          sub_prob,
          sub_alg,
          termination=("n_gen", self.sub_n_gen),
          verbose=False,
      )

      if sub_res.algorithm is not None and sub_res.algorithm.evaluator is not None:
        self.evaluator.n_eval += sub_res.algorithm.evaluator.n_eval

      if sub_res.X is not None and len(sub_res.X) > 0:
        decoded_X = sub_prob.decode_weights(np.atleast_2d(sub_res.X))
        cand_pop = Population.new(X=decoded_X)
        self.evaluator.eval(self.problem, cand_pop)
        new_pops.append(cand_pop)

    if new_pops:
      merged = Population.merge(self.pop, *new_pops)
      target_size = len(self.pop)
      if self.survival is not None:
        self.pop = self.survival.do(
            self.problem, merged, n_survive=target_size
        )
      else:
        self.pop = merged[:target_size]
      self._update_opt()

  def _update_opt(self):
    if self.pop is not None and len(self.pop) > 0:
      F = self.pop.get("F")
      nd_idx = NonDominatedSorting().do(F, only_non_dominated_front=True)
      self.opt = self.pop[nd_idx]

  def _advance(self, infills=None, **kwargs):
    if infills is not None and len(infills) > 0:
      if self.survival is not None:
        merged = Population.merge(self.pop, infills)
        self.pop = self.survival.do(
            self.problem, merged, n_survive=len(self.pop)
        )
      else:
        self.pop = infills[: len(self.pop)]

    self._update_opt()

    if self.wof_period > 0 and self.n_gen % self.wof_period == 0:
      self._run_weighting_phase()


# --- Example Usage ---
if __name__ == "__main__":
  problem = get_problem("wfg1",n_obj=2, n_var=1000)
  wof = WOFAlgorithm(
      base_solver=NSGA2(pop_size=100),
      n_groups=10,
      n_ref=3,
      wof_period=10,
      sub_n_gen=10,
      sub_pop_size=20,
      w_bounds=(0.0, 2.0),
  )

  res = minimize(
      problem,
      wof,
      termination=("n_eval", 100*100),
      seed=42,
      verbose=True,
  )
  print("Final non-dominated solutions:", len(res.F))
  print("Total function evaluations:", res.algorithm.evaluator.n_eval)
