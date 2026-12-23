import math
import numpy as np
import sys
from pymoo.core.population import Population
from pymoo.operators.repair.to_bound import  ToBoundOutOfBoundsRepair
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from lmocso import LMOCSO
from pymoo.algorithms.moo.nsga2 import NSGA2
from sklearn.decomposition import PCA 

from pymoo.operators.mutation.pm import PM
from pymoo.docs import parse_doc_string
from utils import *
from vae import *

from train import train
import torch

import matplotlib.pyplot as plt
set_seed(3256)

"""
Parameters:
dimred:  type of dimensionality reduction techniques
    1-VAE, 2-AE, 3-PCA
lf: loss function
model: list [input_size, hidden_size(s), output_size]
lr: learning rate
batch_size: size of batch, if mini batch training is to be performed
epoch: number of epochs
optimizer: type of optimizer
freq: frequency of training/offspring generation.
"""

class VAEOGLMOCSO(LMOCSO):
    def __init__(self, 
                 pop_size=100, 
                 ref_dirs=None, 
                 rate=0.8, 
                 acc=0.4, 
                 optimizer=None,  
                 model = None, 
                 lf=None, 
                 lr= None, 
                 batch_size = None,
                 epochs = None,
                 freq = None,
                 dimred = 1,
                 **kwargs):
        super().__init__(pop_size=pop_size,
                         ref_dirs=ref_dirs,
                         initial_velocity="zero")
        self.rate = rate
        self.acc = acc
        self.freq = freq
        self.dimred = dimred
        if (dimred == 1):
            self.type = "vae"
            self.optimizer = optimizer
            self.model = model
            self.lr = lr
            self.lf = lf
            self.batch_size = batch_size
            self.epochs = epochs
            self.total_epochs = 0
            self.hist_l_f = np.inf
            self.model_dict = self.model.state_dict()
            self.nds =  NonDominatedSorting()
        elif (dimred == 2):
            self.pca_x = PCA(n_components = 30, random_state=42)
            self.pca_v = PCA(n_components = 30, random_state=42)
        elif (dimred == 3):
            self.type = 'ae'
            self.optimizer = optimizer
            self.model = model
            self.lr = lr
            self.lf = lf
            self.batch_size = batch_size
            self.epochs = epochs
            self.total_epochs = 0
            self.hist_l_f = np.inf
            self.model_dict = self.model.state_dict()
            self.nds =  NonDominatedSorting()
        self.repair = ToBoundOutOfBoundsRepair()
        
    
    def _infill(self):
        r = self.random_state.random()
        
        if self.n_gen % self.freq == 0 :
            if self.dimred == 1:
                F = self.pop.get("F")
                fronts = self.nds.do(F)
                index = fronts[0]
                aux_pop = self.pop[index]
                l = self._train(aux_pop)
                self.hist_l_f = l
                off_f = self._VAEOG(self.pop)
                off = Population.new(X=off_f[0], V=off_f[1])
                off = self.repair(self.problem, off)
                self.batch_size -= 1
            elif self.dimred == 2:
                D = self.pop.get("X").shape
                pca_dim = min(D[0],D[1],30)
                self.pca_x = PCA(n_components = pca_dim, random_state=42)
                self.pca_v = PCA(n_components = pca_dim, random_state=42)
                off_f = self._PCA_LMOCSO(self.pop)
                off = Population.new(X=off_f[0], V=off_f[1])
                off = self.repair(self.problem, off)

            elif self.dimred == 3:
                F = self.pop.get("F")
                fronts = self.nds.do(F)
                index = fronts[0]
                aux_pop = self.pop[index]
                l = self._train(aux_pop)
                self.hist_l_f = l
                off_f = self._AE_LMOCSO(self.pop)
                off = Population.new(X=off_f[0], V=off_f[1])
                off = self.repair(self.problem, off)
                self.batch_size -= 1
        else:
            winner, loser = self._rank_lmocso(random_state=self.random_state)
            X, vel = self._operator(loser, winner, random_state=self.random_state)
            off = Population.new(X=X, V=vel)
            off = self.repair(self.problem, off)
            off = self.mutation(self.problem, off, random_state=self.random_state) 
        
        return off

    def _train(self, pop):
        xl = self.problem.xl
        xu = self.problem.xu 
        X_opt = (pop.get("X") - xl) /(xu - xl)
        x = torch.tensor(X_opt, dtype=torch.float64)

        self.model.train()
        idx = torch.randperm(x.size(0))
        x = x[idx]
        if len(x) > 4:
            if len(x) >= 10:
                l = train(self.type,self.model, x, x, len(x), self.lf, self.lr, self.epochs)
            else:
                l = train(self.type,self.model, x, x, len(x), self.lf, self.lr, self.epochs)
        else:          
            l = train(self.type,self.model, x, x, 1, self.lf, 0.001, self.epochs)

        self.total_epochs += self.epochs
        return l

    def _PCA_LMOCSO(self, pop):
        winner, loser = self._rank_lmocso(random_state=self.random_state)
        X = pop.get("X")
        V = pop.get("V")

        pop_x = self.pca_x.fit_transform(X)
        pop_v = self.pca_v.fit_transform(V)


        loser_v = (pop_v[loser]-vmin)/(vmax-vmin)
        winner_v = (pop_v[winner] - vmin)/(vmax-vmin)

        loser_X = (pop_x[loser]  self.problem.xl) / (self.problem.xu - self.problem.xl)
        winner_X = (pop_x[winner] self.problem.xl) / (self.problem.xu - self.problem.xl)

        N = len(loser)
        r1 = self.random_state.random((N,1))
        r2 = self.random_state.random((N,1))
        

        off_v = r1*loser_v + r2*(winner_X - loser_X)
        off_X = loser_X + off_v + r1*(off_v - loser_v)

        off_vel = self.pca_v.inverse_transform(off_v)* (vmax-vmin) + vmin
        off_dec = self.pca_x.inverse_transform(off_X)
        off_dec = (off_dec * (self.problem.xu - self.problem.xl)) + self.problem.xl
        
        off_dec = np.vstack((off_dec, X[winner]))
        off_vel = np.vstack((off_vel, V[winner]))

        return off_dec, off_vel

    def _AE_LMOCSO(self, pop):
        winner, loser = self._rank_lmocso(random_state=self.random_state)

        loser = pop[loser]
        winner = pop[winner]

        vmax = np.max(pop.get("V"),axis=0)
        vmin = np.min(pop.get("V"),axis=0)

        # normalize velocity
        loser_v = (loser.get("V")-vmin)/(vmax-vmin)
        winner_v = (winner.get("V") - vmin)/(vmax-vmin)

        loser_X = (loser.get("X") - self.problem.xl) / (self.problem.xu - self.problem.xl)
        winner_X = (winner.get("X") - self.problem.xl) / (self.problem.xu - self.problem.xl)

        loser_dec = torch.tensor(loser_X,dtype=torch.float64)
        loser_vel = torch.tensor(loser_v,dtype=torch.float64)
        winner_dec = torch.tensor(winner_X,dtype=torch.float64)
        winner_vel = torch.tensor(winner_v,dtype=torch.float64)

        N = len(loser)
        r1 = self.random_state.random((N,1))
        r2 = self.random_state.random((N,1))

        r_loser_dec = self.model.encode(loser_dec).detach().numpy()
        r_loser_vel = self.model.encode(loser_vel).detach().numpy()

        r_winner_dec = self.model.encode(winner_dec).detach().numpy()
        r_winner_vel = self.model.encode(winner_vel).detach().numpy()
        

        r_off_vel = r1*r_loser_vel + r2*(r_winner_dec - r_loser_dec)
        r_off_dec = r_loser_dec + r_off_vel + r1*(r_off_vel - r_loser_vel)

        off_vel = (self.model.decode(torch.tensor(r_off_vel,dtype=torch.float64)).detach().numpy()) * (vmax-vmin) + vmin
        off_dec = self.model.decode(torch.tensor(r_off_dec,dtype=torch.float64)).detach().numpy()# * (vmax-vmin) + vmin
        off_dec = (off_dec * (self.problem.xu - self.problem.xl)) + self.problem.xl
        
        off_dec = np.vstack((off_dec, winner_X))
        off_vel = np.vstack((off_vel, winner_v))

        return off_dec, off_vel

    def _VAEOG(self, pop):
        
        winner, loser = self._rank_lmocso(random_state=self.random_state)
        

        loser = pop[loser]
        winner = pop[winner]

        vmax = np.max(pop.get("V"),axis=0)
        vmin = np.min(pop.get("V"),axis=0)
        diff = vmax - vmin
        diff[np.isclose(diff, 0, atol=1e-6)] = 1e-6

        loser_v = (loser.get("V")- vmin)/(diff)
        winner_v = (winner.get("V") - vmin)/(diff)

        loser_X = (loser.get("X") - self.problem.xl) / (self.problem.xu - self.problem.xl)
        winner_X = (winner.get("X") - self.problem.xl) / (self.problem.xu - self.problem.xl)

        loser_dec = torch.tensor(loser_X,dtype=torch.float64)
        loser_vel = torch.tensor(loser_v,dtype=torch.float64)
        winner_dec = torch.tensor(winner_X,dtype=torch.float64)
        winner_vel = torch.tensor(winner_v,dtype=torch.float64)

        N = len(loser)
        r1 = self.random_state.random((N,1))
        r2 = self.random_state.random((N,1))

        r_loser_dec = self.model.encode(loser_dec)[2].detach().numpy()
        r_loser_vel = self.model.encode(loser_vel)[2].detach().numpy()

        r_winner_dec = self.model.encode(winner_dec)[2].detach().numpy()
        r_winner_vel = self.model.encode(winner_vel)[2].detach().numpy()
        

        r_off_vel = r1*r_loser_vel + r2*(r_winner_dec - r_loser_dec)
        r_off_dec = r_loser_dec + r_off_vel + r1*(r_off_vel - r_loser_vel)

        off_vel = (self.model.decode(torch.tensor(r_off_vel,dtype=torch.float64)).detach().numpy()) * (diff) + vmin
        off_dec = self.model.decode(torch.tensor(r_off_dec,dtype=torch.float64)).detach().numpy()# * (diff) + vmin
        off_dec = (off_dec * (self.problem.xu - self.problem.xl)) + self.problem.xl
        
        off_dec = np.vstack((off_dec, winner_X))
        off_vel = np.vstack((off_vel, winner_v))

        return off_dec, off_vel

    
    def _advance(self, infills=None, **kwargs):
        pF = self.pop.get("F")
        oF = infills.get("F")
        particles = Population.merge(self.pop, infills)
        self.pop = self.survival.do(self.problem, particles, theta=(self.evaluator.n_eval / self.termination.n_max_evals)**2)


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
        off_dec = loser_dec + off_vel
        
        if self.evaluator.n_eval / self.termination.n_max_evals < 0.8:
            loser_vel_1 = self.random_state.random((N, self.problem.n_var))
            off_vel_1 = r1*loser_vel_1 + r2*(winner_dec - loser_dec)
            off_dec_1 = loser_dec + off_vel_1 + r1*(off_vel_1 - loser_vel_1)

            off_dec = np.vstack((off_dec, off_dec_1))
            off_vel = np.vstack((off_vel, off_vel_1))
            return off_dec, off_vel

        off_dec = np.vstack((off_dec, winner_dec))
        off_vel = np.vstack((off_vel, winner_vel))

        return off_dec, off_vel