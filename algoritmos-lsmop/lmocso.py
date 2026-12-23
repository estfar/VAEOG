import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.initialization import Initialization
from pymoo.operators.mutation.pm import PolynomialMutation

from pymoo.algorithms.moo.rvea import APDSurvival
from pymoo.docs import parse_doc_string
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.util import default_random_state
from pymoo.util.archive import MultiObjectiveArchive
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.core.survival import Survival
from pymoo.operators.repair.to_bound import (
    ToBoundOutOfBoundsRepair,
    set_to_bounds_if_outside,
)
from scipy.spatial.distance import cdist

def cosine_dist(P, R):
    """Pairwise dot product"""
    dot_product = P @ R.T
    normP = np.linalg.norm(P, axis=1, keepdims=True)
    normR = np.linalg.norm(R, axis=1, keepdims=True)
    return 1 - dot_product/(normP @ normR.T) 

class RVEA(Survival):
    def __init__(self, ref_dirs=None, nds=None):
        super().__init__(filter_infeasible=False)
        self.nds = nds if nds is not None else NonDominatedSorting()
        self.ref_dirs = ref_dirs

    def _do(self, problem, pop, theta, *args, random_state=None, n_survive=None, **kwargs):
        F = pop.get("F")
        fronts = self.nds.do(F)
        index = fronts[0]
        aux_pop = pop[index]
        F = aux_pop.get("F")

        """Translate population"""
        if len(F) > 1:
            F = F - np.min(F, axis=0)
        """Calculate the smallest angle between the ref. vectors"""
        #cosine = 1-cosine_dist(self.ref_dirs, self.ref_dirs)
        cosine = 1-cdist(self.ref_dirs, self.ref_dirs, 'cosine')
        np.fill_diagonal(cosine, 0)
        gamma = np.min(np.arccos(cosine), axis=1)

        """Associate each solution with a reference vector"""
        angle = np.arccos(1-cdist(F, self.ref_dirs, 'cosine'))
        associate = np.argmin(angle,axis=1)
        M = problem.n_obj

        """Select a solution for each reference vector"""
        Next = np.full(len(self.ref_dirs), -1)
        for s in np.unique(associate):
            idx = np.where(associate==s)[0]
            APD = (1+M*theta*angle[idx,s]/gamma[s]) * np.sqrt(np.sum(np.pow(F[idx,:], 2), axis=1))
            best = np.argmin(APD)
            Next[s] = idx[best]
        return aux_pop[Next[np.where(Next!=-1)].astype(int)]


class LMOCSO(Algorithm):
    """
    Y. Tian, X. Zheng, X. Zhang, and Y. Jin, ©, IEEE
    Transactions on Cybernetics, 2020, 50(8): 3696-3708.
    """

    """
    Parameters:
    alpha: Penalty parameter alpha of APD (Angle-penalized distance)
    """
    def __init__(
        self,
        pop_size=100,
        ref_dirs=None,
        initial_velocity="zero",  # Increased for better exploration
        sampling=FloatRandomSampling(),
        output=MultiObjectiveOutput(),
        termination=None,
        repair=ToBoundOutOfBoundsRepair(),
        **kwargs,
    ):
        self.ref_dirs = ref_dirs
        super().__init__(output=output, **kwargs)
        self.pop_size = pop_size
        self.sampling = sampling
        self.initialization = Initialization(sampling)
        self.mutation = PolynomialMutation(eta=20)
        self.initial_velocity = initial_velocity
        #self.survival = APDSurvival(ref_dirs=ref_dirs, alpha=alpha)
        self.survival = RVEA(ref_dirs=ref_dirs)
        self.repair = repair
        self.max_velocity_rate = 0.2

    def _initialize_infill(self):
        return self.initialization.do(
            self.problem, self.pop_size, algorithm=self, random_state=self.random_state
        )
    def _initialize_advance(self, infills=None, **kwargs):
        self.pop = infills
        self.V_max = self.max_velocity_rate * (self.problem.xu - self.problem.xl)
        #self.pop = self.survival.do(self.problem, self.pop, algorithm=self)
        self.pop = self.survival.do(self.problem, self.pop, theta=(self.evaluator.n_eval / self.termination.n_max_evals)**2)
        if self.initial_velocity == "random":
            init_V = (
                self.random_state.random((len(self.pop), self.problem.n_var))
                * self.V_max[None, :]
            )
        elif self.initial_velocity == "zero":
            init_V = np.zeros((len(self.pop), self.problem.n_var))
        else:
            raise Exception("Unknown velocity initialization.")

        self.pop.set("V", init_V)
    
    def _infill(self):
        winner, loser = self._rank_lmocso(random_state=self.random_state)
        X, vel = self._operator(loser, winner, random_state=self.random_state)
        off = Population.new(X=X, V=vel)
        off = self.repair(self.problem, off)
        off = self.mutation(self.problem, off, random_state=self.random_state)        
        return off
    
    def _advance(self, infills=None, **kwargs):
        particles = Population.merge(self.pop, infills)
        self.pop = self.survival.do(self.problem, particles, theta=(self.evaluator.n_eval / self.termination.n_max_evals)**2)


    def _rank_lmocso(self, random_state=None):
        """Calculate fitness"""
        N = len(self.pop)
        fitness = self._fitness(self.pop.get("F"))
        rank = []
        if len(self.pop) >= 2:
            rank = random_state.choice(random_state.permutation(N), (N//2)*2, replace=False)
        else:
            rank = np.array([0,0])
            N = 2
        loser = rank[:(N)//2]
        winner = rank[(N)//2:]
        change = np.where(fitness[loser] >= fitness[winner])
        temp = winner[change]
        winner[change] = loser[change]
        loser[change] = temp
        return winner, loser

    def _fitness(self, F):
        N = len(F)
        fmax = np.max(F,axis=0)
        fmin = np.min(F,axis=0)
        F_aux = (F - fmin) / (fmax - fmin)
        Dis = np.full((N,N), np.inf)
        for i in range(N):
            sF = np.maximum(F_aux, F_aux[i,:])
            #for j in (x for x in range(N) if x != i):
            for j in range(N):
                if j != i:
                    Dis[i,j] = np.linalg.norm(F_aux[i,:] - sF[j,:])
        return np.min(Dis, axis=1)
    
    def _operator(self, l, w, random_state=None):
        loser = self.pop[l]
        winner = self.pop[w]
        loser_dec, loser_vel = loser.get("X", "V")
        winner_dec = winner.get("X")
        winner_vel = winner.get("V")
        N = len(loser)

        r1 = random_state.random((N,1))
        r2 = random_state.random((N,1))

        off_vel = r1*loser_vel + r2*(winner_dec - loser_dec)
        off_dec = loser_dec + off_vel + r1*(off_vel - loser_vel)
        
        off_dec = np.vstack((off_dec, winner_dec))
        off_vel = np.vstack((off_vel, winner_vel))

        return off_dec, off_vel


