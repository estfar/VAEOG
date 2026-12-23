import numpy as np
from pymoo.core.problem import Problem 
import math
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

def Schwefel(x):
    return np.max(np.abs(x),axis=1)

def Grienwank(x):
    return np.sum(x**2,axis=1)/4000 - np.prod(np.cos(x/np.sqrt(np.arange(1,x.shape[1]+1))),axis=1) + 1

def sphere(x):
    return np.sum(x**2, axis=1)

def Rosembrock(x):
    n_var = x.shape
    return np.sum(100.0 * (x[:,:-1]**2.0 - x[:,1:])**2.0 + (x[:,:-1]-1.0)**2.0, axis=1)

def Rastrigin(x):
    return np.sum(x**2 - 10 * np.cos(2*np.pi*x) + 10, axis=1)

def Ackley(x):
    return 20 - 20*np.exp(-0.2*np.sqrt(np.sum(x**2,axis=1)/x.shape[1])) - np.exp(np.sum(np.cos(2*np.pi*x), axis=1)/x.shape[1]) + np.exp(1)

class LSMOP(Problem):
    def __init__(self, n_var=None, n_obj=None):
        self.nk = 5
        n_obj = 3 if n_obj is None else n_obj
        n_var = n_obj * 100 if n_var is None else n_var
        xl = np.zeros(n_var)
        xu = np.hstack((np.ones((n_obj-1)), 10.0*np.ones(n_var-n_obj+1)))
        self.encoding = np.ones(n_var)
        self.c = np.zeros((n_obj))
        self.c[0] = 3.8*0.1*(1-0.1)
        for i in range(1,n_obj):
            self.c[i] = 3.8 * self.c[i-1]*(1.0-self.c[i-1])
        self.sublen = np.floor(self.c/np.sum(self.c) * (n_var-n_obj+1.0)/self.nk)
        self.len = np.hstack(([0],np.cumsum(self.sublen*self.nk)))
        super().__init__(n_var=n_var, n_obj=n_obj, xl=xl, xu=xu)


class LSMOP6(LSMOP):

    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = x.copy()
        PopDec[:,M-1:] = (1.0+np.cos(np.arange(M,D+1)/D*np.pi/2.0)) * PopDec[:,M-1:] - PopDec[:,:1]*10.0
        G = np.zeros((N,M))
        for i in range(0, M, 2):
            for j in range(self.nk):
                G[:,i] = G[:,i] + Rosembrock(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])

        for i in range(1,M,2):
            for j in range(self.nk):
                G[:,i] = G[:,i] + Schwefel(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])

        G = G/self.sublen/self.nk
        PopObj = (1.0+G+np.hstack((G[:,1:], np.zeros((N,1))))) * np.fliplr(np.cumprod(np.hstack((np.ones((N,1)),np.cos(PopDec[:,0:self.n_obj-1]*np.pi/2.0))),axis=1))*np.hstack((np.ones((N,1)),np.sin(PopDec[:,M-2::-1]*np.pi/2.0)))
        out['F'] = PopObj
    
    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            div = np.sqrt(np.sum(np.pow(R, 2),axis=1))
            div = div.reshape(-1, 1)
            R = R/div
            return R 
        else:
            a = np.linspace(0, np.pi / 2, 100)[:, None]
            R = [ np.sin(a) @ np.cos(a.T),np.sin(a) @ np.sin(a.T),np.cos(a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r
    
class LSMOP1(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)
        PopDec[:,M-1:] = (1.0+np.arange(M,D+1)/D) * PopDec[:,M-1:] - (PopDec[:,:1]*10.0)
        G = np.zeros((N, M))
        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += self._sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += self._sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])

        G = G / self.sublen / self.nk
        out["F"] = (1.0+G) * np.fliplr(np.cumprod(np.hstack((np.ones((N,1)),PopDec[:,:M-1])), axis=1)) * np.hstack((np.ones((N,1)),1.0-np.fliplr(PopDec[:,:M-1])))

    @staticmethod
    def _sphere(x):
        return np.sum(x**2, axis=1)

    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            return R 
        else:
            a = np.linspace(0, 1, 100)[:, None]
            R = [ a @ a.T, a @ (1 - a.T), (1 - a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r
    
class LSMOP2(LSMOP):  
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1.0+np.arange(M,D+1)/D) * PopDec[:,M-1:] - (PopDec[:,:1]*10.0)
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += Grienwank(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += Schwefel(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        G = G / self.sublen / self.nk
        out["F"] = (1.0+G) * np.fliplr(np.cumprod(np.hstack((np.ones((N,1)),PopDec[:,:M-1])), axis=1)) * np.hstack((np.ones((N,1)),1.0-np.fliplr(PopDec[:,:M-1])))

    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            return R 
        else:
            a = np.linspace(0, 1, 100)[:, None]
            R = [ a @ a.T, a @ (1 - a.T), (1 - a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP3(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1.0+np.arange(M,D+1)/D) * PopDec[:,M-1:] - (PopDec[:,:1]*10.0)
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += Rastrigin(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += Rosembrock(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        G = G / self.sublen / self.nk
        out["F"] = (1.0+G) * np.fliplr(np.cumprod(np.hstack((np.ones((N,1)),PopDec[:,:M-1])), axis=1)) * np.hstack((np.ones((N,1)),1.0-np.fliplr(PopDec[:,:M-1])))
    
    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            return R 
        else:
            a = np.linspace(0, 1, 100)[:, None]
            R = [ a @ a.T, a @ (1 - a.T), (1 - a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP4(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1.0+np.arange(M,D+1)/D) * PopDec[:,M-1:] - (PopDec[:,:1]*10.0)
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += Ackley(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += Grienwank(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        G = G / self.sublen / self.nk
        out["F"] = (1.0+G) * np.fliplr(np.cumprod(np.hstack((np.ones((N,1)),PopDec[:,:M-1])), axis=1)) * np.hstack((np.ones((N,1)),1.0-np.fliplr(PopDec[:,:M-1])))
    
    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            return R 
        else:
            a = np.linspace(0, 1, 100)[:, None]
            R = [ a @ a.T, a @ (1 - a.T), (1 - a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP5(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1+np.cos(np.arange(M,D+1)/D*np.pi/2)) * PopDec[:,M-1:] - PopDec[:,:1]*10
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        G = G / self.sublen / self.nk
        out["F"] = (1+G+np.hstack( (G[:,1:], np.zeros((N,1))) )) * np.fliplr( np.cumprod( np.hstack( (np.ones((N,1)), np.cos(PopDec[:,:M-1]*np.pi/2)) ), axis=1 ) ) * np.hstack( (np.ones((N,1)), np.sin(PopDec[:,M-2::-1]*np.pi/2)) )

    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            div = np.sqrt(np.sum(np.pow(R, 2),axis=1))
            div = div.reshape(-1, 1)
            R = R/div
            return R 
        else:
            a = np.linspace(0, np.pi / 2, 100)[:, None]
            R = [ np.sin(a) @ np.cos(a.T),np.sin(a) @ np.sin(a.T),np.cos(a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP7(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1+np.cos(np.arange(M,D+1)/D*np.pi/2)) * PopDec[:,M-1:] - PopDec[:,:1]*10
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += Ackley(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += Rosembrock(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        G = G / self.sublen / self.nk
        out["F"] = (1+G+np.hstack( (G[:,1:], np.zeros((N,1))) )) * np.fliplr( np.cumprod( np.hstack( (np.ones((N,1)), np.cos(PopDec[:,:M-1]*np.pi/2)) ), axis=1 ) ) * np.hstack( (np.ones((N,1)), np.sin(PopDec[:,M-2::-1]*np.pi/2)) )
    
    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            div = np.sqrt(np.sum(np.pow(R, 2),axis=1))
            div = div.reshape(-1, 1)
            R = R/div
            return R 
        else:
            a = np.linspace(0, np.pi / 2, 100)[:, None]
            R = [ np.sin(a) @ np.cos(a.T),np.sin(a) @ np.sin(a.T),np.cos(a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP8(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1+np.cos(np.arange(M,D+1)/D*np.pi/2)) * PopDec[:,M-1:] - PopDec[:,:1]*10
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += Grienwank(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        G = G / self.sublen / self.nk
        out["F"] = (1+G+np.hstack( (G[:,1:], np.zeros((N,1))) )) * np.fliplr( np.cumprod( np.hstack( (np.ones((N,1)), np.cos(PopDec[:,:M-1]*np.pi/2)) ), axis=1 ) ) * np.hstack( (np.ones((N,1)), np.sin(PopDec[:,M-2::-1]*np.pi/2)) )
    
    def _calc_pareto_front(self, n_points=100):
        if self.n_obj == 2:
            R = get_reference_directions("das-dennis", 2, n_points=n_points)
            div = np.sqrt(np.sum(np.pow(R, 2),axis=1))
            div = div.reshape(-1, 1)
            R = R/div
            return R 
        else:
            a = np.linspace(0, np.pi / 2, 100)[:, None]
            R = [ np.sin(a) @ np.cos(a.T),np.sin(a) @ np.sin(a.T),np.cos(a) * np.ones_like(a.T)]
            r = np.column_stack((R[0].flatten().reshape(-1,1),R[1].flatten().reshape(-1,1),R[2].flatten().reshape(-1,1)))
            return r

class LSMOP9(LSMOP):
    def _evaluate(self, x, out, *args, **kwargs):
        N, D = x.shape
        M = self.n_obj
        PopDec = np.copy(x)

        PopDec[:,M-1:] = (1+np.cos(np.arange(M,D+1)/D*np.pi/2)) * PopDec[:,M-1:] - PopDec[:,:1]*10
        G = np.zeros((N, M))

        for i in range(0, M, 2):
            for j in range(0,self.nk):
                G[:,i] += sphere(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        for i in range(1,M,2):
            for j in range(0,self.nk):
                G[:,i] += Ackley(PopDec[:,int(self.len[i]+M-1+(j)*self.sublen[i]) : int(self.len[i]+M-1+(j+1)*self.sublen[i])])
        
        G = 1 + np.sum( G/self.sublen/self.nk,axis=1)
        PopObj = np.zeros((N,M))
        PopObj[:,:M-1] = PopDec[:,:M-1]
        PopObj[:,M-1] = (1+G)*( M-np.sum(PopObj[:,:M-1]/(1+G.reshape(-1,1))*(1+np.sin(3*np.pi*PopObj[:,:M-1])),axis=1) )
        out["F"] = PopObj
    
    def _calc_pareto_front(self, n_points=100):
        nd = NonDominatedSorting()
        if self.n_obj == 2:
            x = np.linspace(0.0, 1.0, n_points)
            y = 2 * (2.0-x/2.0*(1.0+np.sin(3*np.pi*x)))
            x = x.reshape(-1,1)
            y = y.reshape(-1,1)
            F = np.hstack((x,y))
            fronts = nd.do(F, only_non_dominated_front=True)
            return F[fronts]
        else:
            v = np.linspace(0,1,100)
            x, y = np.meshgrid(v,v)
            z = 2*(3-x/2*(1+np.sin(3*np.pi*x))-y/2*(1+np.sin(3*np.pi*y)))
            s = np.hstack((x.reshape(-1,1), y.reshape(-1,1)))
            s = np.hstack((s, z.reshape(-1,1)))
            f = nd.do(s,only_non_dominated_front=True)
            return s[f]


