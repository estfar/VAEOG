from pymoo.algorithms.moo.nsga2 import NSGA2
from lmocso import LMOCSO
from pymoo.core.population import Population
from pymoo.operators.repair.to_bound import  ToBoundOutOfBoundsRepair
import math
import numpy as np

class FDVCSO(LMOCSO):
    def __init__(self, pop_size=100, ref_dirs=None, rate=0.8, acc=0.4, optimizer=None, t=None, **kwargs):
        super().__init__(pop_size=pop_size,
                         ref_dirs=ref_dirs,
                         initial_velocity="zero")
        self.rate = rate
        self.acc = acc
        self.optimizer = optimizer
        self.type = t
    
    def _infill(self):
        winner, loser = self._rank_lmocso(random_state=self.random_state)
        X, vel = self._operator(loser, winner, random_state=self.random_state)
        off = Population.new(X=X, V=vel)
        off = self.repair(self.problem, off)
        off = self.mutation(self.problem, off, random_state=self.random_state)  
        if self.evaluator.n_eval / self.termination.n_max_evals <= self.rate:
            off_f = self._FDVoperator(off)
            off = Population.new(X=off_f, V=vel)
            off = self.repair.do(self.problem, off)
        return off
    
    def _FDVoperator(self, pop):
        X = pop.get("X")
        
        total = 1
        S = math.floor(math.sqrt(2*self.rate*total/self.acc))
        Step = np.zeros((S+2))

        for i in range(S+1):
            Step[i] =(S*i-i*i/2)*self.acc 
        
        Step[S+1] = self.rate * total # compensation step

        # Fuzzy operation
        R = self.problem.xu - self.problem.xl
        itr = self.evaluator.n_eval/self.termination.n_max_evals
        for k in range(S+1):
            i = k+1
            if itr > Step[k] and itr <= Step[i]:
                gamma_a = R*np.pow(10., float(-i))* np.floor(np.pow(10.,i) * np.pow(R,-1.) * (X - self.problem.xl)) + self.problem.xl
                gamma_b = R*np.pow(10,float(-i)) * np.ceil(np.pow(10.,i)* np.pow(R,-1.) * (X - self.problem.xl)) + self.problem.xl
                Xa = (X-gamma_a)
                Xb = (gamma_b-X)
                Xa[Xa == 0 ] = 1e-64
                Xb[Xb == 0 ] = 1e-64
                miu1 = 1./ Xa
                miu2 = 1./ Xb
                logical = (miu1-miu2) > 0
                X = gamma_b
                X[np.where(logical)] = gamma_a[np.where(logical)]
        return X
    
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
        
        if self.evaluator.n_eval / self.termination.n_max_evals < self.rate:
            loser_vel_1 = self.random_state.random((N, self.problem.n_var))
            off_vel_1 = r1*loser_vel_1 + r2*(winner_dec - loser_dec)
            off_dec_1 = loser_dec + off_vel_1 + r1*(off_vel_1 - loser_vel_1)

            off_dec = np.vstack((off_dec, off_dec_1))
            off_vel = np.vstack((off_vel, off_vel_1))
            return off_dec, off_vel

        off_dec = np.vstack((off_dec, winner_dec))
        off_vel = np.vstack((off_vel, winner_vel))

        return off_dec, off_vel


class FDV(NSGA2):
    def __init__(self,
                 pop_size=100,
                 rate=0.8,
                 acc=0.4,
                 optimizer=None,
                 t=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.pop_size = pop_size
        self.rate = rate
        self.acc = acc
        self.optimizer = optimizer
        self.type = t
        self.repair = ToBoundOutOfBoundsRepair()
    
    def _infill(self):
        off = self.mating.do(self.problem, self.pop, self.n_offsprings, algorithm=self, random_state=self.random_state)
        if self.evaluator.n_eval / self.termination.n_max_evals <= self.rate:
            off_f = self._FDVoperator(off)
            off = Population.new("X", off_f)
            off = self.repair.do(self.problem, off)
        return off
    
    def _FDVoperator(self, pop):
        X = pop.get("X")
        
        total = 1
        S = math.floor(math.sqrt(2*self.rate*total/self.acc))
        Step = np.zeros((S+2))

        for i in range(S+1):
            Step[i] =(S*i-i*i/2)*self.acc 
        
        Step[S+1] = self.rate * total # compensation step

        # Fuzzy operation
        R = self.problem.xu - self.problem.xl
        itr = self.evaluator.n_eval/self.termination.n_max_evals
        for k in range(S+1):
            i = k+1
            if itr > Step[k] and itr <= Step[i]:
                gamma_a = R*np.pow(10., float(-i))* np.floor(np.pow(10.,i) * np.pow(R,-1.) * (X - self.problem.xl)) + self.problem.xl
                gamma_b = R*np.pow(10,float(-i)) * np.ceil(np.pow(10.,i)* np.pow(R,-1.) * (X - self.problem.xl)) + self.problem.xl
                Xa = (X-gamma_a)
                Xb = (gamma_b-X)
                Xa[Xa == 0 ] = 1e-64
                Xb[Xb == 0 ] = 1e-64
                miu1 = 1./ Xa
                miu2 = 1./ Xb
                logical = (miu1-miu2) > 0
                X = gamma_b
                X[np.where(logical)] = gamma_a[np.where(logical)]
        return X

