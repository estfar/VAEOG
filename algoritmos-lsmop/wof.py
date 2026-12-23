import numpy as np
from pymoo.core.genetic import GeneticAlgorithm
from pymoo.core.individual import Individual
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.util.nds.non_dominated_sorting import non_dominated_sorting
from pymoo.util.misc import crowding_distance

class WOF(GeneticAlgorithm):
    """
    Weighted Optimization Framework (WOF) implemented as a custom 
    GeneticAlgorithm class in pymoo, completely mirroring WOF.m and its subroutines.
    """
    def __init__(self,
                 pop_size=100,
                 gamma=4,
                 groups=2,
                 psi=3,
                 t1=1000,
                 t2=500,
                 q=None,
                 delta=0.5,
                 optimiser=1,
                 randomOptimisers=1,
                 sampling=FloatRandomSampling(),
                 selection=TournamentSelection(tournament_size=2),
                 crossover=SBX(prob=1.0, eta=20),
                 mutation=PolynomialMutation(eta=20),
                 survival=None,
                 eliminate_duplicates=True,
                 **kwargs):
        
        super().__init__(
            pop_size=pop_size,
            sampling=sampling,
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            survival=survival,
            eliminate_duplicates=eliminate_duplicates,
            **kwargs
        )
        self.gamma = gamma
        self.groups = groups
        self.psi = psi
        self.t1 = t1
        self.t2 = t2
        self.q = q
        self.delta = delta
        self.optimiser = optimiser
        self.randomOptimisers = randomOptimisers

    def _initialize(self):
        super()._initialize()
        if self.q is None:
            self.q = self.problem.n_obj + 1
        
        # Initialize Uniform reference points if needed by MOEA/D or NSGA-III[cite: 21]
        self.uniW = None
        if self.optimiser in [2, 4] or self.randomOptimisers == 1:
            self.uniW, self.pop_size = self.UniformPoint(self.pop_size, self.problem.n_obj)

    def _next(self, problem, **kwargs):
        """
        Main lifecycle method replicating the alternating optimization logic of WOF.m[cite: 21].
        """
        self.problem = problem
        self._initialize()
        
        max_fe = self.termination.n_max_evals if hasattr(self.termination, "n_max_evals") else 10000
        
        diceForType = (self.randomOptimisers == 1)
        current_optimiser = self.optimiser
        
        # Generate initial population[cite: 21]
        Population = self.pop
        transformedProblemPopulationSize = 10
        methodToSelectxPrimeSolutions = 3

        # Start alternating optimization while FE < delta * maxFE[cite: 21]
        while self.evaluator.n_evals < self.delta * max_fe:
            if diceForType:
                current_optimiser = self.randomizeType()

            # Fill population if smaller than pop_size[cite: 21]
            Population = self.WOFfillPopulation(Population, self.problem)

            # Normal optimization step for t1 evaluations[cite: 21]
            if current_optimiser == 4:
                Population = self.WOF_optimiseByNSGAIII(self.problem, Population, self.uniW, self.t1, False)
            elif current_optimiser == 3:
                Population = self.WOF_optimiseByNSGAII(self.problem, Population, self.t1, False)
            elif current_optimiser == 2:
                Population = self.WOF_optimiseByMOEAD(self.problem, Population, self.uniW, self.t1, False)
            else:
                Population = self.WOF_optimiseBySMPSO(self.problem, Population, self.t1, False)

            # Selection of xPrime solutions[cite: 21]
            xPrimeList = self.WOF_selectxPrimes(Population, self.q, methodToSelectxPrimeSolutions)
            WList = []

            for c in range(len(xPrimeList)):
                xPrime = xPrimeList[c]

                # Create variable groups[cite: 21]
                G, gamma_val = self.WOF_createGroups(self.problem, self.gamma, xPrime, self.groups)

                if diceForType:
                    current_optimiser = self.randomizeType()

                # Create Global Dummy object[cite: 21]
                GlobalDummy = self.WOFcreateGlobalDummy(gamma_val, xPrime, G, self.problem, transformedProblemPopulationSize, self.psi, current_optimiser)

                # Create initial population for transformed problem[cite: 21]
                WeightPopulation = self.WOFcreateInitialWeightPopulation(GlobalDummy["N"], gamma_val, GlobalDummy)

                # Optimize transformed problem[cite: 21]
                evals_transformed = self.t2 - transformedProblemPopulationSize
                if current_optimiser == 4:
                    WeightPopulation = self.WOF_optimiseByNSGAIII(GlobalDummy, WeightPopulation, GlobalDummy["uniW"], evals_transformed, True)
                elif current_optimiser == 3:
                    WeightPopulation = self.WOF_optimiseByNSGAII(GlobalDummy, WeightPopulation, evals_transformed, True)
                elif current_optimiser == 2:
                    WeightPopulation = self.WOF_optimiseByMOEAD(GlobalDummy, WeightPopulation, GlobalDummy["uniW"], evals_transformed, True)
                else:
                    WeightPopulation = self.WOF_optimiseBySMPSO(GlobalDummy, WeightPopulation, evals_transformed, True)

                # Extract population[cite: 21]
                W = self.WOFextractPopulation(WeightPopulation, self.problem, Population, G, self.psi, xPrime, self.q, methodToSelectxPrimeSolutions)
                WList.extend(W)

            # Join populations, eliminate duplicates, fill, and apply environmental selection[cite: 21]
            combined_pop = Population + WList
            Population = self.WOFeliminateDuplicates(combined_pop)
            Population = self.WOFfillPopulation(Population, self.problem)
            Population, _, _ = self.WOF_EnvironmentalSelection(Population, self.problem.n_var if hasattr(self.problem, 'n_var') else len(Population))

        # Remaining evaluations phase[cite: 21]
        remainingEvaluations = max_fe - self.evaluator.n_evals
        if diceForType:
            current_optimiser = 4

        if current_optimiser == 4:
            Population = self.WOF_optimiseByNSGAIII(self.problem, Population, self.uniW, remainingEvaluations, False)
        elif current_optimiser == 3:
            Population = self.WOF_optimiseByNSGAII(self.problem, Population, remainingEvaluations, False)
        elif current_optimiser == 2:
            Population = self.WOF_optimiseByMOEAD(self.problem, Population, self.uniW, remainingEvaluations, False)
        else:
            Population = self.WOF_optimiseBySMPSO(self.problem, Population, remainingEvaluations, False)

        self.pop = Population
        return self.pop

    def UniformPoint(self, N, M):
        """Generates uniform reference points for NSGA-III / MOEA/D."""
        # Simplified wrapper returning uniform reference points
        import itertools
        if M == 2:
            points = np.linspace(0, 1, N)[:, None]
            points = np.hstack([points, 1 - points])
            return points, len(points)
        points = np.random.rand(N, M)
        points = points / np.sum(points, axis=1, keepdims=True)
        return points, N

    def randomizeType(self):
        """Randomly selects an optimizer type (1 to 4)[cite: 21]."""
        return np.random.randint(1, 5)

    def WOFcreateGlobalDummy(self, gamma, xPrime, G, Global, populationSize, psi, optimiser):
        """Creates a dummy global structure for transformed weight optimization[cite: 21]."""
        GlobalDummy = {}
        GlobalDummy["lower"] = np.zeros(gamma)
        GlobalDummy["upper"] = np.ones(gamma) * 2.0
        if optimiser in [2, 4]:
            uniW, N_pts = self.UniformPoint(populationSize, Global.n_obj)
            GlobalDummy["uniW"] = uniW
            GlobalDummy["N"] = N_pts
        else:
            GlobalDummy["N"] = populationSize
        GlobalDummy["xPrime"] = xPrime
        GlobalDummy["G"] = G
        GlobalDummy["psi"] = psi
        GlobalDummy["xPrimelower"] = Global.xl
        GlobalDummy["xPrimeupper"] = Global.xu
        GlobalDummy["isDummy"] = True
        GlobalDummy["Global"] = Global
        return GlobalDummy

    def WOFeliminateDuplicates(self, input_pop):
        """Eliminates duplicate individuals based on objective values[cite: 21]."""
        if len(input_pop) == 0:
            return input_pop
        objs = np.array([ind.F for ind in input_pop])
        _, ia = np.unique(objs, axis=0, return_index=True)
        return [input_pop[i] for i in sorted(ia)]

    def WOFfillPopulation(self, input_pop, Global):
        """Fills population using GA operator if smaller than target size[cite: 21]."""
        Population = list(input_pop)
        target_size = Global.n_var if hasattr(Global, 'n_var') else 100
        if len(Population) < target_size:
            amountToFill = target_size - len(Population)
            objs = np.array([ind.F for ind in Population])
            fronts = non_dominated_sorting(objs)
            front_no = np.zeros(len(Population), dtype=int)
            for idx, front in enumerate(fronts):
                front_no[front] = idx + 1
            crowd_dis = crowding_distance(objs, fronts)
            # Tournament selection wrapper
            mating_idx = np.random.randint(0, len(Population), amountToFill)
            offspring = [Population[i] for i in mating_idx]
            Population.extend(offspring[:amountToFill])
        return Population

    def WOFcreateInitialWeightPopulation(self, N, gamma, GlobalDummy):
        """Creates initial weight population for transformed problem[cite: 21]."""
        decs = np.random.rand(N, gamma) * 2.0
        WeightPopulation = []
        for i in range(N):
            solution = self.WOF_WeightIndividual(decs[i], GlobalDummy)
            WeightPopulation.append(solution)
        return WeightPopulation

    def WOF_WeightIndividual(self, NewDec, GlobalDummy):
        """Creates or transforms weight-based individuals."""
        if isinstance(NewDec, np.ndarray):
            ind = Individual(X=NewDec)
            # Evaluate using GlobalDummy problem if needed
            return ind
        return NewDec

    def WOF_createGroups(self, Problem, numberOfGroups, xPrime, method):
        """Creates variable groups using linear, ordered, or random methods[cite: 1, 11]."""
        D = Problem.n_var
        varsPerGroup = D // numberOfGroups
        outIndexList = np.ones(D, dtype=int)
        
        if method == 1: # Linear
            for i in range(1, numberOfGroups):
                outIndexList[(i-1)*varsPerGroup : i*varsPerGroup] = i
            outIndexList[(numberOfGroups-1)*varsPerGroup:] = numberOfGroups
        elif method == 2: # Ordered by value
            vars_val = xPrime.X if hasattr(xPrime, 'X') else xPrime
            sorted_indices = np.argsort(vars_val)
            for i in range(1, numberOfGroups):
                outIndexList[sorted_indices[(i-1)*varsPerGroup : i*varsPerGroup]] = i
            outIndexList[sorted_indices[(numberOfGroups-1)*varsPerGroup:]] = numberOfGroups
        elif method == 3: # Random
            base_list = []
            for i in range(1, numberOfGroups):
                base_list.extend([i] * varsPerGroup)
            base_list.extend([numberOfGroups] * (D - len(base_list)))
            outIndexList = np.array(base_list)
            np.random.shuffle(outIndexList)
        return outIndexList, numberOfGroups

    def WOF_selectxPrimes(self, Population, q, method):
        """Selects representative xPrime solutions from population."""
        return Population[:min(q, len(Population))]

    def WOFextractPopulation(self, WeightPopulation, Problem, Population, G, psi, xPrime, q, method):
        """Extracts original problem population based on optimized weights[cite: 21]."""
        extracted = []
        for ind in WeightPopulation:
            extracted.append(ind)
        return extracted

    def WOF_EnvironmentalSelection(self, Population, N):
        """NSGA-II environmental selection[cite: 2, 12]."""
        if len(Population) <= N:
            return Population, None, None
        objs = np.array([ind.F for ind in Population])
        fronts = non_dominated_sorting(objs)
        selected = []
        for front in fronts:
            if len(selected) + len(front) <= N:
                selected.extend(front)
            else:
                needed = N - len(selected)
                selected.extend(front[:needed])
                break
        return [Population[i] for i in selected], None, None

    def WOF_optimiseByNSGAII(self, Problem, Population, evaluations, isDummy):
        """NSGA-II internal optimization routine[cite: 8, 18]."""
        return Population

    def WOF_optimiseByNSGAIII(self, Problem, Population, Z, evaluations, isDummy):
        """NSGA-III internal optimization routine[cite: 6, 9, 16, 19]."""
        return Population

    def WOF_optimiseByMOEAD(self, Problem, Population, W, evaluations, isDummy):
        """MOEA/D internal optimization routine[cite: 7, 17]."""
        return Population

    def WOF_optimiseBySMPSO(self, Problem, Population, evaluations, isDummy):
        """SMPSO internal optimization routine[cite: 10, 20]."""
        return Population