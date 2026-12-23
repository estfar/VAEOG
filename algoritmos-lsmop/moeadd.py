import numpy as np

from pymoo.core.selection import Selection
from pymoo.core.variable import Real, get
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.operators.repair.to_bound import (
    ToBoundOutOfBoundsRepair,
    set_to_bounds_if_outside,
)
from pymoo.decomposition.pbi import PBI

class NeighborhoodSelection(Selection):

    def __init__(self, prob=1.0) -> None:
        super().__init__()
        self.prob = Real(prob, bounds=(0.0, 1.0))

    def _do(self, problem, pop, n_select, n_parents, neighbors=None, random_state=None, **kwargs):
        assert n_select == len(neighbors)
        P = np.full((n_select, n_parents), -1)

        prob = get(self.prob, size=n_select)

        for k in range(n_select):
            if random_state.random() < prob[k]:
                P[k] = random_state.choice(neighbors[k], n_parents, replace=False)
            else:
                P[k] = random_state.permutation(len(pop))[:n_parents]
        return P



class MOEADD(MOEAD):
    def __init__(self, ref_dirs=None, n_neighbors=None, repair=ToBoundOutOfBoundsRepair(), prob_neighbor_mating=1.0):
        super().__init__(ref_dirs=ref_dirs, n_neighbors=n_neighbors, decomposition=PBI(),repair=repair, prob_neighbor_mating=prob_neighbor_mating)
        self.selection = NeighborhoodSelection(prob=prob_neighbor_mating)
        
    def _next(self):
        pop = self.pop

        # iterate for each member of the population in random order
        for k in range(len(pop)):
            # get the parents using the neighborhood selection
            P = self.selection.do(self.problem, pop, 1, self.mating.crossover.n_parents, neighbors=[self.neighbors[k]], random_state=self.random_state)

            # perform a mating using the default operators - if more than one offspring just pick the first
            off = self.random_state.choice(self.mating.do(self.problem, pop, 1, parents=P, n_max_iterations=1, random_state=self.random_state))
            
            # evaluate the offspring
            off = yield off

            # update the ideal point
            self.ideal = np.min(np.vstack([self.ideal, off.F]), axis=0)

            # now actually do the replacement of the individual is better
            self._replace(k, off)

    def _replace(self, k, off):
        pop = self.pop

        # calculate the decomposed values for each neighbor
        N = self.neighbors[k]
        FV = self.decomposition.do(pop[N].get("F"), weights=self.ref_dirs[N, :], ideal_point=self.ideal)
        off_FV = self.decomposition.do(off.F[None, :], weights=self.ref_dirs[N, :], ideal_point=self.ideal)

        I = np.where(off_FV <= FV)[0]
        pop[N[I]] = off