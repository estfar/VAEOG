import numpy as np
from scipy.spatial.distance import cdist

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.core.initialization import Initialization
from pymoo.operators.repair.to_bound import ToBoundOutOfBoundsRepair
from pymoo.util.ref_dirs import get_reference_directions

class LERD(Algorithm):
    def __init__(self,pop_size=100, ref_dirs=None, sN=3, N_dva=10, gen_dva=20, **kwargs):
        """
        LERD: Large-scale evolutionary algorithm with reformulated decision variable analysis.
        
        Parameters:
        -----------
        sN : int
            Number of sampled points in SparseFit.
        N_dva : int
            Population size used in the DVA optimization loop.
        gen_dva : int
            Number of iterations for DVA optimization.
        """
        super().__init__(**kwargs)
        self.sN = sN
        self.N = N_dva
        self.pop_size = pop_size
        self.gen_dva = gen_dva
        self.sampling = FloatRandomSampling()
        self.repair = ToBoundOutOfBoundsRepair()
        self.eliminate_duplicates = False
        self.initialization = Initialization(
            self.sampling, repair=self.repair, eliminate_duplicates=self.eliminate_duplicates
        )
        self.ref_dirs = ref_dirs
        
    
    def _initialize_advance(self, infills=None):
        self.W = get_reference_directions("das-dennis", self.problem.n_obj, n_points=100) if self.ref_dirs is None else self.ref_dirs
        self.pop = self.initialization.do(self.problem, self.pop_size, algorithm=self, random_state=self.random_state)
        self.evaluator.eval(self.problem, self.pop, algorithm=self)
        self.pop = self._evolve_by_moead(self.problem, self.pop, self.W, deltaG=20, random_state=self.random_state)
        
        self.par = {
            'N': self.N,
            'sN': self.sN,
            'Dec': self.random_state.random((self.N, self.problem.n_var)) > 0.5,
            'fit': np.zeros((self.N, 2)),
            'gen': self.gen_dva
        }
        print(f'Init advance')


    def _infill(self):
        return None

    def _advance(self, infills):
        t0 = self.evaluator.n_eval
        # Reformulated optimization loop acting on decision variable mask
        self.par, new_pop = self._reformulated_optimization(self.problem, self.pop, self.par,random_state=self.random_state)
        pop = Population.merge(self.pop, new_pop)
        self.pop = self._environment_selection(pop, self.pop_size)
        
        # Second Stage: Alternating Convergent (DV) / Distribution (PV) Optimization
        for g in range(self.par['N']):
            dv_indices = np.where(self.par['Dec'][g, :] == 1)[0]
            self.pop = self._second_optimization(self.problem, self.pop, dv_indices, flag=1, random_state=self.random_state)
            
            pv_indices = np.where(self.par['Dec'][g, :] == 0)[0]
            self.pop = self._second_optimization(self.problem, self.pop, pv_indices, flag=1, random_state=self.random_state)
            
        # Dynamically calculate generation steps for MOEA/D cleanup base on spent evaluations
        spent_fe = self.evaluator.n_eval - t0
        deltaG = int(np.ceil(spent_fe /  self.pop_size))
        self.pop = self._evolve_by_moead(self.problem, self.pop, self.W, deltaG, random_state=self.random_state)
        self.pop.set("n_gen", self.n_iter)
        return True
        
    #def _result(self):
    #    return self.pop

    # -------------------------------------------------------------------------
    # Helper Components & Internal Sub-routines
    # -------------------------------------------------------------------------
    
    @staticmethod
    def _environment_selection(pop, N):
        """Replicates EnvironmentSelection.m (NSGA-II environmental selection)"""
        F = pop.get("F")
        # Non-dominated Sorting
        fronts = NonDominatedSorting().do(F, n_stop_if_ranked=N)
        
        next_indices = []
        for front in fronts:
            if len(next_indices) + len(front) <= N:
                next_indices.extend(front)
            else:
                # Crowding distance selection for the edge front truncation
                front_pop = pop[front]
                cd = LERD._crowding_distance(front_pop.get("F"))
                rank = np.argsort(-cd)  # Descending sorting
                needed = N - len(next_indices)
                next_indices.extend(front[rank[:needed]])
                break
                
        return pop[next_indices]

    @staticmethod
    def _fitness_selection(fitness, N):
        """Replicates FitnessSelection.m (NSGA-II selection on temporary fitness matrix)"""
        fronts = NonDominatedSorting().do(fitness, n_stop_if_ranked=N)
        
        next_indices = []
        front_no = np.zeros(fitness.shape[0], dtype=int)
        crowd_dis = np.zeros(fitness.shape[0])
        
        for f_idx, front in enumerate(fronts):
            front_no[front] = f_idx + 1
            cd = LERD._crowding_distance(fitness[front, :])
            crowd_dis[front] = cd
            
            if len(next_indices) + len(front) <= N:
                next_indices.extend(front)
            else:
                rank = np.argsort(-cd)
                needed = N - len(next_indices)
                next_indices.extend(front[rank[:needed]])
                break
                
        return next_indices, front_no[next_indices], crowd_dis[next_indices]

    @staticmethod
    def _crowding_distance(F):
        """Calculates crowding distances across dynamic fronts."""
        n_points, n_obj = F.shape
        if n_points <= 2:
            return np.full(n_points, np.inf)
            
        cd = np.zeros(n_points)
        for m in range(n_obj):
            sort_idx = np.argsort(F[:, m])
            cd[sort_idx[0]] = np.inf
            cd[sort_idx[-1]] = np.inf
            
            f_max = F[sort_idx[-1], m]
            f_min = F[sort_idx[0], m]
            scale = (f_max - f_min) if (f_max - f_min) > 1e-6 else 1e-6
            
            for i in range(1, n_points - 1):
                cd[sort_idx[i]] += (F[sort_idx[i+1], m] - F[sort_idx[i-1], m]) / scale
        return cd

    #@staticmethod
    def _evolve_by_moead(self, problem, pop, W, deltaG, random_state):
        """Replicates EvolveByMOEAD.m"""
        F = pop.get("F")
        N_pop = len(pop)
        
        # Scaling weight matrices
        f_max, f_min = np.max(F, axis=0), np.min(F, axis=0)
        W_scaled = W * (f_max - f_min)
        
        B = cdist(W_scaled, W_scaled, metric='euclidean')
        B_sort = np.argsort(B, axis=1)
        neighbors_size = int(np.ceil(N_pop / 10))
        B_neighbors = B_sort[:, :neighbors_size]
        
        # Ideal Reference Tracker
        Z = np.min(F, axis=0)
        # Tchebycheff Mapping Optimization
        g = np.zeros((N_pop, N_pop))
        for i in range(N_pop):
            diff = np.abs(pop[i].F - Z)
            g[i, :] = np.max(diff / (W_scaled + 1e-6), axis=1)
        rank = np.argsort(g, axis=1)
        associate = np.full(N_pop, -1, dtype=int)
        for i in range(N_pop):
            unassigned = np.where(associate[rank[i, :]] == -1)[0][0]
            associate[rank[i, unassigned]] = i
            
        pop = pop[associate]
        # Mutation updates DE style
        X = pop.get("X")
        for k in range(deltaG):
            for i in range(N_pop):
                if random_state.random() < 0.9:
                    P = B_neighbors[i, random_state.permutation(neighbors_size)]
                else:
                    P = random_state.permutation(N_pop)
                # Stand-in DE Operator: Cr=0.5, F=0.5 style vector calculations
                # Offspring = X[i] + 0.5 * (X[P[0]] - X[P[1]]) boundary clipped
                off_x = X[i] + 0.5 * (X[P[0]] - X[P[1]])
                off_x = np.clip(off_x, problem.xl, problem.xu)
                
                offspring = Population.new(X=np.atleast_2d(off_x))

                self.evaluator.eval(problem, offspring, algorithm=self)
                
                Z = np.minimum(Z, offspring[0].F)
                
                # Check metrics via Tchebycheff updates
                g_old = np.max(np.abs(pop[P].get("F") - Z) / (W_scaled[P, :] + 1e-6), axis=1)
                g_new = np.max(np.abs(offspring[0].F - Z) / (W_scaled[P, :] + 1e-6), axis=1)
                
                replace_mask = g_old >= g_new

                pop[P[replace_mask]] = offspring[0]

                #for idx, replace in enumerate(replace_mask):
                #    if replace:
                #        pop[P[idx]].X = off_x
                #        pop[P[idx]].F = F
                        
                        
        return pop

    #@staticmethod
    def _sparse_fit(self, problem, archive, par, mask, random_state=None):
        """Replicates SparseFit inside LERD.m"""
        F_arch = archive.get("F")
        X_arch = archive.get("X")
        
        f_min, f_max = np.min(F_arch, axis=0), np.max(F_arch, axis=0)
        x_min, x_max = np.min(X_arch, axis=0), np.max(X_arch, axis=0)
        
        con = LERD._cal_con(f_min, f_max, F_arch)
        best_index = np.argmin(con)
        
        arc_dec = np.tile(X_arch[best_index, :], (par['sN'], 1))
        arc_obj = np.tile(F_arch[best_index, :], (par['sN'], 1))

        upper = np.tile(x_max, (par['sN'], 1))
        lower = np.tile(x_min, (par['sN'], 1))
        
        fitness = np.zeros((par['N'], 2))
        sampled_populations = []
        alpha = 0.25
        
        for i in range(par['N']):
            temp_dec = np.copy(arc_dec)
            noise = alpha * random_state.uniform(0, 1, (par['sN'], problem.n_var)) * (upper - lower)

            mask_indices = np.where(mask[i, :])[0]
            #temp_pop = Population.new("X", arc_dec, "F", arc_obj)
            
            #if len(mask_indices) > 0:
            temp_dec[:, mask_indices] = noise[:, mask_indices]
            temp_pop = Population.new(X=temp_dec)
            self.evaluator.eval(problem, temp_pop, algorithm=self)

            temp_con = LERD._cal_con(f_min, f_max, temp_pop.get("F"))
            fitness[i, 0] = np.min(temp_con)
            fitness[i, 1] = np.sum(mask[i, :])
            sampled_populations.append(temp_pop)

        return Population.merge(*sampled_populations), fitness

    #@staticmethod
    def _second_optimization(self, problem, pop, PV, flag, random_state=None):
        """Replicates SecondOptimization algorithm strategy profile"""
        N = len(pop)
        f_min, f_max = np.min(pop.get("F"), axis=0), np.max(pop.get("F"), axis=0)
        con = LERD._cal_con(f_min, f_max, pop.get("F"))
        
        # Tournament selection pool emulation
        mating_pool = random_state.choice(N, size=2*N, replace=True) # Proxy representation

        off_dec = pop[mating_pool[:N]].get("X")
        if flag == 0:
            # Stand-in Simulated Binary Crossover (SBX) + Polynomial Mutation (PM) 
            # behavior representing OperatorGA
            X_mating = pop[random_state.randint(0, N, size=N)].get("X")
            new_dec = SBX(prob=1.0, eta=20).do(problem, X_mating)[:N]
            new_dec = PM(prob=1.0/problem.n_var, eta=20).do(problem, new_dec)
        else:
            # Replicating OperatorDE adjustments 
            next_idx = random_state.integers(0, N, size=2*N)
            p1 = pop[next_idx[:N]].get("X")
            p2 = pop[next_idx[N:]].get("X")
            new_dec = pop.get("X") + 0.5 * (p1 - p2)
            new_dec = np.clip(new_dec, problem.xl, problem.xu)

            n_p = Population.new("X", new_dec)
            
            new_dec = PM(prob=self.problem.n_obj/problem.n_var, eta=20).do(problem, n_p).get("X")
            
        
        
        
        off_dec[:, PV] = new_dec[:, PV]
        
        #print(f'Antes de la eval: {self.evaluator.n_eval}') 
        offspring = Population.new(X=off_dec)
        self.evaluator.eval(problem, offspring, algorithm=self)
        #print(f'Después de la eval: {self.evaluator.n_eval}') 
        off = LERD._environment_selection(Population.merge(pop, offspring), N)
        
        return off

    def _reformulated_optimization(self, problem, pop, par, random_state=None):
        """Replicates ReformulatedOptimization internal processing loop"""
        temp_pop, par['fit'] = self._sparse_fit(problem, pop, par, par['Dec'] > 0, random_state=random_state)
        next_indices, front_no, crowd_dis = self._fitness_selection(par['fit'], par['N'])
        
        # Adjust dynamic parameters structure matrix array length
        par['Dec'] = par['Dec'][next_indices, :]
        par['fit'] = par['fit'][next_indices, :]
        
        for _ in range(par['gen']):
            # Emulated selection process via deterministic tournaments
            mating_pool = random_state.choice(par['N'], size=2*par['N'], replace=True)
            
            off_mask = self._binary_variation(
                par['Dec'][mating_pool[:par['N']], :],
                par['Dec'][mating_pool[par['N']:], :],
                self.random_state
            )
            
            off_pop, mask_fit = self._sparse_fit(problem, pop, par, off_mask > 0,random_state=random_state)
            temp_pop = Population.merge(temp_pop, off_pop)
            
            total_fit = np.vstack([par['fit'], mask_fit])
            total_dec = np.vstack([par['Dec'], off_mask])
            
            next_indices, _, _ = self._fitness_selection(total_fit, par['N'])
            par['Dec'] = total_dec[next_indices, :]
            par['fit'] = total_fit[next_indices, :]
            
        return par, temp_pop

    @staticmethod
    def _binary_variation(p1, p2, random_state=None):
        """Replicates BinaryVariation.m (One point crossover and mask bit mutations)"""
        N, D = p1.shape
        k = np.tile(np.arange(D), (N, 1)) > np.tile(random_state.integers(0, D, size=(N, 1)), (1, D))
        
        off1, off2 = np.copy(p1), np.copy(p2)
        off1[k] = p2[k]
        off2[k] = p1[k]
        
        offspring = np.vstack([off1, off2])
        
        # Mutation check profiles
        site = random_state.random(offspring.shape) < (1.0 / D)
        offspring[site] = ~offspring[site]
        return offspring

    @staticmethod
    def _cal_con(f_min, f_max, F):
        """Replicates calCon.m boundary tracking objective normalizations"""
        denom = (f_max - f_min) + 1e-6
        normalized = (F - f_min) / denom
        return np.sum(normalized, axis=1)

    @staticmethod
    def _uniform_point(N, M):
        """Generates structured standard target uniform vector boundaries grids."""
        # Simple fallback uniform point logic: creates identity weight vectors if multi-dim mesh isn't defined
        H = np.eye(M)
        if N <= M:
            return H[:N, :]
        repeats = int(np.ceil(N / M))
        W = np.tile(H, (repeats, 1))[:N, :]
        return W / np.atleast_2d(np.sum(W, axis=1)).T
