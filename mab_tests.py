from pgmpy.models import DiscreteBayesianNetwork # type: ignore
from pgmpy.factors.discrete import TabularCPD # type: ignore
from pgmpy.base import DAG # type: ignore
from pgmpy.inference.CausalInference import CausalInference # type: ignore
import unittest
import pytest
from mab_sim import *
from statistics import mean

# ----------------------------------------------------------------
# Simulation Constants
# ----------------------------------------------------------------

# Set to True to see generated graphs / terminal output
VERBOSE = True
N = 1000
T = 1000

RND_ERR = "[X] For greedy moves, your agent must break ties in highest action-value at random"
REG_ERR = "[X] Your agent's cumulative regret should be near the threshold"
OPT_ERR = "[X] Your agent's probability of optimal action should be near this threshold"


# ----------------------------------------------------------------
# Simulation Helper Methods
# ----------------------------------------------------------------

def get_simple_sim() -> tuple[SimModel, "DiscreteBayesianNetwork", list[str], list[int], list[str]]:
    '''
    Returns the simple sim Bayesian Network with only decision X and outcome Y,
    and regularly spaced reward distribution.
    
    Returns:
        tuple[SimModel, list[str], list[int], list[str]]:
            SimModel:
                The Causal Bayesian Network encoding this simulation environment
            list[str]:
                The list of decision variable names
            list[int]:
                The list of decision variable cardinalities
            list[str]:
                The list of outcome variables (assumed to be just Y for this assignment)
    '''
    dec_vars = ["X"]
    dec_card = [4]
    out_vars = ["Y"]
    structure = [('X', 'Y')]
    simple_sim = DiscreteBayesianNetwork(structure)
    dag = DiscreteBayesianNetwork(structure)
    x_dist = TabularCPD('X', 4, [[0.25], [0.25], [0.25], [0.25]])
    y_dist = TabularCPD('Y', 2, 
                    # X = 0    1    2    3
                        [[0.4, 0.6, 0.3, 0.5], 
                         [0.6, 0.4, 0.7, 0.5]],
                        dec_vars, dec_card)
    
    simple_sim.add_cpds(x_dist, y_dist)
    
    sim_model = SimModel(simple_sim, dec_vars, out_vars, name="simple_sim")
    return sim_model, dag, dec_vars, dec_card, out_vars

def get_simple_context_sim() -> tuple[SimModel, "DiscreteBayesianNetwork", list[str], list[int], list[str], list[int], list[str]]:
    '''
    Returns the simplest contextual sim Bayesian Network with decision X, outcome Y,
    and context variable Z.
    
    Returns:
        tuple[SimModel, list[str], list[int], list[str]]:
            SimModel:
                The Causal Bayesian Network encoding this simulation environment
            list[str]:
                The list of decision variable names
            list[int]:
                The list of decision variable cardinalities
            list[str]:
                The list of context variable names
            list[int]:
                The list of context variable cardinalities
            list[str]:
                The list of outcome variables (assumed to be just Y for this assignment)
    '''
    dec_vars = ["X"]
    dec_card = [2]
    context_vars = ["Z"]
    context_card = [2]
    out_vars = ["Y"]
    structure = [('Z', 'X'), ('Z', 'Y'), ('X', 'Y')]
    simple_context_sim = DiscreteBayesianNetwork(structure)
    dag = DiscreteBayesianNetwork(structure)
    z_dist = TabularCPD('Z', 2, [[0.5], [0.5]])
    x_dist = TabularCPD('X', 2,
                    # Z = 0     1
                        [[0.75, 0.4],
                         [0.25, 0.6]],
                         context_vars, context_card)
    y_dist = TabularCPD('Y', 2, 
                    # X = 0    0    1    1
                    # Z = 0    1    0    1
                        [[0.4, 0.6, 0.7, 0.5], 
                         [0.6, 0.4, 0.3, 0.5]],
                        dec_vars + context_vars, dec_card + context_card)
    
    simple_context_sim.add_cpds(z_dist, x_dist, y_dist)
    
    sim_model = SimModel(simple_context_sim, dec_vars, out_vars, name="simple_context_sim")
    return sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars

def get_advanced_context_sim() -> tuple[SimModel, "DiscreteBayesianNetwork", list[str], list[int], list[str], list[int], list[str]]:
    '''
    Returns a more advanced contextual sim Bayesian Network with decision X, outcome Y,
    and context variables S, R, W, Z.
    
    Returns:
        tuple[SimModel, list[str], list[int], list[str]]:
            SimModel:
                The Causal Bayesian Network encoding this simulation environment
            list[str]:
                The list of decision variable names
            list[int]:
                The list of decision variable cardinalities
            list[str]:
                The list of context variable names
            list[int]:
                The list of context variable cardinalities
            list[str]:
                The list of outcome variables (assumed to be just Y for this assignment)
    '''
    dec_vars = ["X"]
    dec_card = [2]
    context_vars = ["S", "R", "W", "Z"]
    context_card = [2]
    out_vars = ["Y"]
    structure = [('Z', 'X'), ('R', 'X'), ('Z', 'Y'), ('S', 'Y'), ('W', 'Z'), ('W', 'S'), ('X', 'Y')]
    simple_context_sim = DiscreteBayesianNetwork(structure)
    dag = DiscreteBayesianNetwork(structure)
    r_dist = TabularCPD('R', 2, [[0.3], [0.7]])
    w_dist = TabularCPD('W', 2, [[0.6], [0.4]])
    z_dist = TabularCPD('Z', 2,
                    # W = 0     1
                        [[0.75, 0.4],
                         [0.25, 0.6]],
                         ["W"], context_card)
    s_dist = TabularCPD('S', 2,
                    # W = 0     1
                        [[0.5, 0.2],
                         [0.5, 0.8]],
                         ["W"], context_card)
    x_dist = TabularCPD('X', 2,
                    # R = 0    0    1    1
                    # Z = 0    1    0    1
                        [[0.4, 0.6, 0.7, 0.5], 
                         [0.6, 0.4, 0.3, 0.5]],
                         ["R", "Z"], context_card*2)
    y_dist = TabularCPD('Y', 2, 
                    # X = 0    0    0    0    1    1    1    1
                    # Z = 0    0    1    1    0    0    1    1
                    # S = 0    1    0    1    0    1    0    1
                        [[0.4, 0.8, 0.5, 0.1, 0.7, 0.1, 0.3, 0.5], 
                         [0.6, 0.2, 0.5, 0.9, 0.3, 0.9, 0.7, 0.5]],
                        ["X", "Z", "S"], context_card*3)
    
    simple_context_sim.add_cpds(w_dist, r_dist, s_dist, z_dist, x_dist, y_dist)
    
    sim_model = SimModel(simple_context_sim, dec_vars, out_vars, name="advanced_context_sim")
    return sim_model, dag, dec_vars, dec_card, context_vars, context_card * 4, out_vars


def get_advanced_exp_context_sim() -> tuple[SimModel, "DiscreteBayesianNetwork", list[str], list[int], list[str], list[int], list[str]]:
    '''
    Returns a more advanced contextual sim Bayesian Network with decision X, outcome Y,
    and context variables S, R, W, Z, but where decision X has been randomized (as by
    an external intervention).
    
    Returns:
        tuple[SimModel, list[str], list[int], list[str]]:
            SimModel:
                The Interventional-subgraph Causal Bayesian Network encoding this simulation environment
            list[str]:
                The list of decision variable names
            list[int]:
                The list of decision variable cardinalities
            list[str]:
                The list of context variable names
            list[int]:
                The list of context variable cardinalities
            list[str]:
                The list of outcome variables (assumed to be just Y for this assignment)
    '''
    dec_vars = ["X"]
    dec_card = [2]
    context_vars = ["S", "R", "W", "Z"]
    context_card = [2]
    out_vars = ["Y"]
    structure = [('Z', 'Y'), ('S', 'Y'), ('W', 'Z'), ('W', 'S'), ('X', 'Y')]
    simple_context_sim = DiscreteBayesianNetwork(structure)
    dag = DiscreteBayesianNetwork(structure)
    w_dist = TabularCPD('W', 2, [[0.6], [0.4]])
    z_dist = TabularCPD('Z', 2,
                    # W = 0     1
                        [[0.75, 0.4],
                         [0.25, 0.6]],
                         ["W"], context_card)
    s_dist = TabularCPD('S', 2,
                    # W = 0     1
                        [[0.5, 0.2],
                         [0.5, 0.8]],
                         ["W"], context_card)
    x_dist = TabularCPD('X', 2, [[0.5], [0.5]])
    y_dist = TabularCPD('Y', 2, 
                    # X = 0    0    0    0    1    1    1    1
                    # Z = 0    0    1    1    0    0    1    1
                    # S = 0    1    0    1    0    1    0    1
                        [[0.4, 0.8, 0.5, 0.1, 0.7, 0.1, 0.3, 0.5], 
                         [0.6, 0.2, 0.5, 0.9, 0.3, 0.9, 0.7, 0.5]],
                        ["X", "Z", "S"], context_card*3)
    
    simple_context_sim.add_cpds(w_dist, s_dist, z_dist, x_dist, y_dist)
    
    sim_model = SimModel(simple_context_sim, dec_vars, out_vars, name="advanced_context_exp_sim")
    return sim_model, dag, dec_vars, dec_card, context_vars, context_card * 4, out_vars


# ----------------------------------------------------------------
# Unit Tests
# ----------------------------------------------------------------

class MABTests(unittest.TestCase):
    """
    Unit tests for validating the MAB agent functionality. Notes:
    - If this is the set of tests provided in the solution skeleton, it represents an
      incomplete set that you are expected to add to to adequately test your submission!
    - Your correctness score on the assignment will be assessed by a more complete,
      grading set of unit tests.
    - A portion of your style grade will also come from proper type hints; remember to
      validate your submission using `mypy .` and ensure that no issues are found.
    """
    
    def test_old_mab_agents_thompson_sampling_full(self) -> None:
        sim_model, dag, dec_vars, dec_card, out_vars = get_simple_sim()
        (cum_reg, cum_opt) = run_sim(
            agents = [
                TSAgent(dec_vars, dec_card)
            ],
            agent_names = [
                "TS"
            ],
            sim_model = sim_model,
            N = N,
            T = T,
            SIM_NAME = self._testMethodName,
            verbose = VERBOSE,
            contexts = False
        )
        self.assertAlmostEqual(0.95, cum_opt[0][-1], delta=0.05, msg=OPT_ERR)
        self.assertAlmostEqual(24, cum_reg[0][-1], delta=4, msg=REG_ERR)
        
    def test_old_mab_agents_context_basic(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_simple_context_sim()
        (cum_reg, cum_opt) = run_sim(
            agents = [
                ContextBlindAgent(dec_vars, dec_card, context_vars, context_card),
                ContextualAgent(dec_vars, dec_card, context_vars, context_card)
            ],
            agent_names = [
                "Context-blind",
                "Context-sensitive"
            ],
            sim_model = sim_model,
            N = N,
            T = T,
            SIM_NAME = self._testMethodName,
            verbose = VERBOSE,
            contexts = True
        )
        self.assertGreater(cum_reg[0][-1], cum_reg[1][-1], "[X] Your context-sensitive agent's regret must outperform the context-blind")
        self.assertGreater(30, cum_reg[1][-1], msg=REG_ERR)
        
    def test_old_mab_agents_context_advanced(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        (cum_reg, cum_opt) = run_sim(
            agents = [
                ContextBlindAgent(dec_vars, dec_card, context_vars, context_card),
                ContextualAgent(dec_vars, dec_card, context_vars, context_card)
            ],
            agent_names = [
                "Context-blind",
                "Context-sensitive"
            ],
            sim_model = sim_model,
            N = N,
            T = T,
            SIM_NAME = self._testMethodName,
            verbose = VERBOSE,
            contexts = True
        )
        self.assertGreater(cum_reg[0][-1], cum_reg[1][-1], "[X] Your context-sensitive agent's regret must outperform the context-blind")
        self.assertGreater(40, cum_reg[1][-1], msg=REG_ERR)
    
    def test_mab_agents_context_subset(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        (cum_reg, cum_opt) = run_sim(
            agents = [
                ContextBlindAgent(dec_vars, dec_card, context_vars, context_card),
                ContextualAgent(dec_vars, dec_card, context_vars, context_card),
                ContextualSubsetAgent(dec_vars, dec_card, context_vars, context_card, ["R"]),
                ContextualSubsetAgent(dec_vars, dec_card, context_vars, context_card, ["R", "W"]),
                ContextualSubsetAgent(dec_vars, dec_card, context_vars, context_card, ["R", "W", "S"])
            ],
            agent_names = [
                "Context-blind",
                "Context-ignoring []",
                "Context-ignoring [R]",
                "Context-ignoring [R, W]",
                "Context-ignoring [R, W, S]",
            ],
            sim_model = sim_model,
            N = N,
            T = T,
            SIM_NAME = self._testMethodName,
            verbose = VERBOSE,
            contexts = True
        )
        CONTEXT_SUBSET_ERR = "[X] Your context subset agent's regrets suggest improper implementation; e.g., for the Context-ignoring [R, W] agent, only contexts {Z, S} should be used."
        self.assertGreater(cum_reg[0][-1], cum_reg[1][-1], msg=CONTEXT_SUBSET_ERR)
        self.assertGreater(cum_reg[1][-1], cum_reg[2][-1], msg=CONTEXT_SUBSET_ERR)
        self.assertGreater(cum_reg[2][-1], cum_reg[3][-1], msg=CONTEXT_SUBSET_ERR)
        self.assertGreater(cum_reg[3][-1], cum_reg[4][-1], msg=CONTEXT_SUBSET_ERR)
    
    def test_mab_agents_causal(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        (cum_reg, cum_opt) = run_sim(
            agents = [
                ContextBlindAgent(dec_vars, dec_card, context_vars, context_card),
                ContextualAgent(dec_vars, dec_card, context_vars, context_card),
                CausalContextualAgent(dec_vars, dec_card, context_vars, context_card, "Y", sim_model.model),
                ObservationalContextualAgent(dec_vars, dec_card, context_vars, context_card, "Y", sim_model.model)
            ],
            agent_names = [
                "Context-blind",
                "Context-all",
                "Context-causal",
                "Context-obs",
            ],
            sim_model = sim_model,
            N = N,
            T = T,
            SIM_NAME = self._testMethodName,
            verbose = VERBOSE,
            contexts = True,
            missing_data_chance = 0.3
        )
        
        self.assertAlmostEqual(24, cum_reg[2][-1], delta=8, msg="[X] Your causal decision maker's regret deviates from the correct solution's")
        self.assertAlmostEqual(81, cum_reg[3][-1], delta=9, msg="[X] Your observational decision maker's regret deviates from the correct solution's")
        
        
if __name__ == '__main__':
    unittest.main()