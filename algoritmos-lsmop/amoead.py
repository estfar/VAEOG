import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.population import Individual
from pymoo.core.initialization import Initialization
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.crossover.dex import de_differential

from pymoo.docs import parse_doc_string
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.util import default_random_state

from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.algorithms.moo.moead import MOEAD 
from pymoo.util.randomized_argsort import randomized_argsort
from pymoo.decomposition.pbi import PBI
from model import MLP
from scipy.spatial.distance import cdist

import torch
from torch.optim import SGD
from torch.optim import Adam
import torch.nn.functional as tF

import matplotlib.pyplot as plt

from models import *


from pymoo.core.decomposition import Decomposition


class Tchebicheff1(Decomposition):

    def _do(self, F, weights, **kwargs):
        v = np.abs(F - self.utopian_point) #* weights
        for i in range(len(weights)):
            zeros = np.where(weights[i] == 0)
            weights[i,zeros] = 0.0001
            v[i] *= weights[i]
        tchebi = v.max(axis=1)
        return tchebi

from pymoo.operators.repair.to_bound import (
    ToBoundOutOfBoundsRepair,
    set_to_bounds_if_outside,
)



def cosine_dist(P, R):
    """Pairwise dot product"""
    dot_product = P @ R.T
    normP = np.linalg.norm(P, axis=1, keepdims=True)
    normR = np.linalg.norm(R, axis=1, keepdims=True)
    return dot_product/(normP @ normR.T) 

def dist(v1, v2):
    return np.linalg.norm(v1-v2)

def dist2(v1, v2):
    ip = np.sum(v1 * v2)
    refLenSq = np.sum(v2 * v2)
    norm = np.sum(v1*v2)

    refLenSq = np.sqrt(refLenSq)
    norm = np.sqrt(norm)
    d0 = np.abs(ip) / refLenSq
    return np.sqrt(norm*norm - d0*d0)


#def train_loop(X, target, model, lr):
def getSolutionSet(pop, s_size, nd,  c_f, random_state):
    F = pop.get("F")
    fronts = nd.do(F)
    remain = s_size
    sel = []
    front = fronts[0]
    f = 0
    while remain >= len(front):
        sel += front.tolist()
        remain -= len(front)
        f += 1
        front = fronts[f]
        
    if remain > 0 and remain < len(front):
        crowding_of_front = c_f.do(F[front, :])
        I = randomized_argsort(crowding_of_front, order='descending', method='numpy', random_state=random_state)
        sel += front[I[:remain]].tolist()
    
    return np.array(sel)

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

def normalize(v, ideal, nadir):
    return (v-ideal)/(nadir-ideal)

class AMOEAD(MOEAD):
    def __init__(self,
                 ref_dirs=None,
                 decomposition=None,
                 model=None, 
                 K=10,
                 lr=0.1,
                 epochs=1,
                 repair=ToBoundOutOfBoundsRepair(),
                 **kwargs
                ):
        self.K = K 
        self.lr = lr
        self.epochs = epochs
        self.nd = NonDominatedSorting()
        self.c_f = get_crowding_function("cd")
        """Initizalize model"""
        self.repair = repair
        super().__init__(ref_dirs=ref_dirs, n_neighbors=20, repair=repair)
        self.model = model
        self.mutation = PolynomialMutation(prob=1.0,eta=20.0)
        #self.decomposition = Tchebicheff1()
        self.w1 = []
        self.w2 = []
        
    
    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills, **kwargs)
        D = self.problem.n_var
        self.ideal = np.min(self.pop.get("F"), axis=0)
        self.nadir = np.max(self.pop.get("F"), axis=0)

    def _next(self):
        pop = self.pop
        F = pop.get("F")
        
        # 1. Non dominated sorting and crowding ranking
        Se, Sp = classifySolutions(F, self.nd, self.c_f, self.random_state)
        
        F_norm = (F - self.ideal) / (self.nadir -  self.ideal)

        # compute the angle between each s_e and s_p to find argmin
        cosine = cdist(F_norm[Sp,:], F_norm[Se,:], 'cosine')
        angle = np.arccos(cosine)

        x_l = Se[np.argmin(angle, axis=1)]
        
        # exchange more convergent solutions
        dist_Sp = np.linalg.norm(F_norm[Sp], axis=1)
        dist_x_l = np.linalg.norm(F_norm[x_l], axis=1)

        change = np.where(dist_x_l >= dist_Sp)
        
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
        gdv = gdv * (self.problem.xu - self.problem.xl) + self.problem.xl

        typeSel = self.random_state.uniform(low=0.0, high=1.0, size=N) 
        typeSel = typeSel < 1.0
        P = np.zeros((N, 2), dtype=int)
        #padres
        
        k = 0
        for n in self.neighbors:
            if typeSel[k]:
                P[k] = self.random_state.choice(n[1:],2, replace=False)
            else:
                index = np.arange(N)
                index = index[index != k]
                P[k] = self.random_state.choice(index, 2, replace=False)
            k +=1
        C = 1.0
        deF = 0.5
        
        Xp = X + deF*(gdv - X) + deF*(X[P[:,0]] - X[P[:,1]])
        
        off = Population.new("X", Xp)
        # repair solutions
        off = self.repair(self.problem, off)

        # mutation
        off = self.mutation.do(self.problem, off, random_state=self.random_state)
        off = yield off

        
        
        newPop = Population.merge(pop, off)
        newPop = newPop[getSolutionSet(newPop, int(1.2*N), self.nd, c_f=self.c_f, random_state=self.random_state)]

        self.ideal = np.min(np.vstack([self.ideal, newPop.get("F")]), axis=0)
        self.nadir = np.max(np.vstack([self.nadir, newPop.get("F")]), axis=0)
        # selection
        clusters = []

        for i in range(N):
            clusters.append([])

        for i, sol in enumerate(newPop):
            d_min = dist2(normalize(sol.F, self.ideal, self.nadir), self.ref_dirs[0,:])
            n_min = 0
            for n in range(1,N):
                d = dist2(normalize(sol.F, self.ideal, self.nadir), self.ref_dirs[n,:])
                if d < d_min:
                    d_min = d
                    n_min = n
            clusters[n_min].append(i)

        remain = N 
        finalPop =[]

        while remain > 0:
            minfit = 0
            minID = 0
            fit = 0
            candidateSet = []
            for i in range(N):
                if len(clusters[i]) > 0:
                    minfit = self.decomposition.do(newPop[clusters[i][0]].F, weights=self.ref_dirs[i], ideal_point=self.ideal)
                    minID = 0
                    for c in range(1, len(clusters[i])):
                        fit = self.decomposition.do(newPop[clusters[i][c]].F, weights=self.ref_dirs[i], ideal_point=self.ideal)
                        if fit < minfit : 
                            minfit = fit
                            minID = c
                    candidateSet.append(newPop[clusters[i][minID]])
                    clusters[i].pop(minID)
            if remain >= len(candidateSet):
                finalPop += candidateSet
                remain -= len(candidateSet)   
            else:
                #candidateSet = self.random_state.permutation(candidateSet).tolist()
                finalPop += candidateSet[:remain]  
                break

        for i in range(N):
            self.pop[i] = finalPop[i]

        """
        #fig, ax = plt.subplots()
        #ax.scatter(self.pop.get("F")[:,0], self.pop.get("F")[:,1], marker='*')
        for l in range(len(pop)):
            rnd = self.random_state.uniform(low=0.0, high=1.0)
            typeSel = 0 if rnd < 0.9 else 1
            
            #with torch.no_grad():
            _, gdv = model.forward(X_norm[l]) #.detach().numpy()
            #gdv = (gdv * (self.problem.xu - self.problem.xl)) + self.problem.xl

            # Seleccionar dos individuos de entre la mitad de la población no dominada:
            if typeSel == 1:
                index = np.arange(len(pop))
            else:
                index = self.neighbors[l]

            P = self.random_state.choice(index[index!=l], 2, replace=False)
            M = X[P]   
            rep = 2

            if rep == 0:
                r1 = self.random_state.random()
                r2 = self.random_state.random()
                Xp = X[l] + r1*(X[l]-gdv) + r2*(M[0] - M[1])
            elif rep == 1:
                r1 = self.random_state.random()
                r2 = self.random_state.random()
                Xp = X[l] + r1*(M[0]) + r2*(M[1])
            else:
                C = 1.0
                deF = 0.5
                Xp = X[l] + deF*(gdv - X[l]) + deF*(M[0] - M[1])
            
            off = Population.new("X", [Xp])
            
            # repair solutions
            off = self.repair(self.problem, off)

            # mutation
            off = self.mutation.do(self.problem, off, random_state=self.random_state)

            # evaluate
            off = yield off 

            self._replace(l, off[0], typeSel)
        #ax.scatter(self.pop.get("F")[:,0], self.pop.get("F")[:,1])
        #plt.show()
        """
    
    def _replace(self, k, off, t=0):
        pop = self.pop
        t = 1
        if t == 0:
            N = self.neighbors[k]
        else:
            N = np.arange(len(pop))
        
        # for each weight, examine all population
        FV = self.decomposition.do(pop[N].get("F"), weights=self.ref_dirs[N], ideal_point=self.ideal)
        off_FV = self.decomposition.do(off.F[None, :], weights=self.ref_dirs[N], ideal_point=self.ideal)
        
        I = np.where(off_FV <= FV)[0]
        
        if len(I) > 2:
            #I = self.random_state.permutation(I)
            I = self.random_state.choice(I, 2, replace=False)
        pop[N[I]] = off
    