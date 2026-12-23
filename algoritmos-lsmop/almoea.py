import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.population import Individual
from pymoo.core.initialization import Initialization
from pymoo.operators.mutation.pm import PM


from pymoo.docs import parse_doc_string
from pymoo.util import default_random_state
from pymoo.algorithms.moo.nsga2 import NSGA2

from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from pymoo.util.randomized_argsort import randomized_argsort
from model import MLP
from scipy.spatial.distance import cdist

from pymoo.operators.repair.to_bound import (
    ToBoundOutOfBoundsRepair,
    set_to_bounds_if_outside,
)

import matplotlib.pyplot as plt


class ALMOEA(NSGA2):
    def __init__(self,**kwargs):

        super().__init__(**kwargs)
        self.nd = NonDominatedSorting()
        self.c_f = get_crowding_function("cd")
        self.K =10
        self.mutation = PM(prob=1.0, eta=20)
        self.repair = ToBoundOutOfBoundsRepair()

    def _infill(self):

        pop = self.pop
        F = pop.get("F")
        
        # 1. Non dominated sorting and crowding ranking
        Se, Sp = classifySolutions(F, self.nd, self.c_f, self.random_state)
        
        f_min = np.min(F, axis=0)
        f_max = np.max(F, axis=0)

        F_norm = (F - f_min) / (f_max -  f_min)

        # compute the angle between each s_e and s_p to find argmin
        cosine = 1-cdist(F_norm[Sp,:], F_norm[Se,:], 'cosine')
        angle = np.arccos(np.abs(cosine))

        x_l = Se[np.argmin(angle, axis=1)]
        
        # exchange more convergent solutions
        dist_Sp = np.linalg.norm(F_norm[Sp], axis=1)
        dist_x_l = np.linalg.norm(F_norm[x_l], axis=1)

        change = np.where(dist_x_l <= dist_Sp)
        
        temp = Sp[change]
        Sp[change] = x_l[change]
        x_l[change] = temp

        X = pop.get("X")

        X_norm = (X - self.problem.xl) / (self.problem.xu - self.problem.xl)

        D = self.problem.n_var
        model = MLP(D, D, self.K, 0.1, 0.0, random_state=self.random_state)
        #if(self.n_gen > 2):
        #    model.set_weights(self.w1, self.w2)
        
        for i in range(len(Sp)):
            model.train(X_norm[Sp[i]], X_norm[x_l[i]])

    
        #poblacional:
        N=len(pop)

        _, gdv = model.forward(X_norm)
        #gdv = gdv * (self.problem.xu - self.problem.xl) + self.problem.xl

        P = np.zeros((N, 2), dtype=int)
        #padres
        
        k = 0
        for n in range(N):
            index = np.arange(N)
            index = index[index != n]
            P[n] = self.random_state.choice(index, 2, replace=False)
        C = 1.0
        deF = 0.5
        
        r1 = self.random_state.random((N,1))
        r2 = self.random_state.random((N,1))

        Xp = X + r1*(X-gdv) + r2*(X[P[:,0]] - X[P[:,1]])

        off = Population.new("X", Xp)
        # repair solutions
        
        off = self.repair(self.problem, off)

        # mutation
        off = self.mutation.do(self.problem, off, random_state=self.random_state)

        return off

parse_doc_string(ANSGA2.__init__)

def classifySolutions(popObj, nd, c_f, random_state):
    F = popObj
    N = len(F)
    ts_size = N//2
    remain = ts_size
    fronts = nd.do(F)
    Se = []
    Sp = []
    f = 0
    front = fronts[f]
    n_fronts = len(fronts)

    # Select the first ND ranked solutions
    while remain >= len(front):
        Se += front.tolist()
        remain -= len(front)
        f += 1
        front = fronts[f]
        
    if remain > 0:
        crowding_of_front = c_f.do(F[front, :])
        I = randomized_argsort(crowding_of_front, order='descending', method='numpy', random_state=random_state)
        Se += front[I[:remain]].tolist()
        Sp += front[I[remain:]].tolist()
        f += 1

    while f < n_fronts:
        Sp += fronts[f].tolist()
        f+=1

    Se = np.array(Se)
    Sp = np.array(Sp)
    return Se, Sp