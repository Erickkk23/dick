'''
analysis.py

Warmup exercise designed to breed familiarity with causal toolbox methods.
Refer to spec for particular CBNs under study.
'''

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork # type: ignore
from pgmpy.factors.discrete import TabularCPD # type: ignore
from pgmpy.base import DAG # type: ignore
from pgmpy.inference.CausalInference import CausalInference # type: ignore
from pgmpy.inference import VariableElimination # type: ignore

def compute_query_from_G_using_do(cbn: "DiscreteBayesianNetwork", do_var: str, do_val: int, out_var: str, out_val: int) -> float:
    """
    Computes P(Y = y | do(X = x)) in the given pre-intervention CBN for the given
    intervention value X = x using the given do-operator in pgmpy.
    
    Parameters:
        cbn (DiscreteBayesianNetwork):
            The Causal Bayesian Network modeling the system in this exercise.
        do_var (str):
            The variable in the given CBN being intervened upon.
            -> In our query example, this would be X
        do_val (int):
            The value that the intervened variable is being forced to.
            -> In our query example, this would be the x in X = x
        out_var (str):
            The outcome / query variable
            -> In our query example, this would be Y
        out_val (int):
            The outcome / query variable value being requested
            -> In our query example, this would be the y in Y = y
    
    Example:
        # P(Y = 1 | do(X = 0))
        do_x_0_result = compute_query_from_G_using_do(cbn, do_var="X", do_val=0, out_var="Y", out_val=1)
    """
    # TODO! Problem 7
    return -1.0

def compute_query_from_G_using_adjustment(cbn: "DiscreteBayesianNetwork", do_var: str, do_val: int, out_var: str, out_val: int) -> float:
    """
    Computes P(Y = y | do(X = x)) in the given pre-intervention CBN for the given
    intervention value X = x WITHOUT using the do-operator in pgmpy; in other words,
    must use some form of adjustment to compute the query.
    
    [!] Simplifying assumption: assume any adjustment sets contain a maximum of 1 variable
    [!] Simplifying assumption: assume all variables are binary
    
    Parameters:
        cbn (DiscreteBayesianNetwork):
            The Causal Bayesian Network modeling the system in this exercise.
        do_var (str):
            The variable in the given CBN being intervened upon.
            -> In our query example, this would be X
        do_val (int):
            The value that the intervened variable is being forced to.
            -> In our query example, this would be the x in X = x
        out_var (str):
            The outcome / query variable
            -> In our query example, this would be Y
    
    Example:
        # P(Y = 1 | do(X = 0)) = ??? (what do-free expressions can be used to compute this?)
        do_x_0_result = compute_query_from_G_using_adjustment(cbn, do_var="X", do_val=0, out_var="Y", out_val=1)
    """
    # TODO! Problem 8
    return -1.0

def compute_query_from_G_x_using_no_do(cbn: "DiscreteBayesianNetwork", do_var: str, do_val: int, out_var: str, out_val: int) -> float:
    """
    Computes P(Y = y | do(X = x)) in the given POST-intervention CBN for the given
    intervention value X = x WITHOUT using the do-operator in pgmpy.
    
    Parameters:
        cbn (DiscreteBayesianNetwork):
            The Causal Bayesian Network modeling the system in this exercise.
            [!] Note: in this problem, the CBN represents the interventional-
                subgraph, do(X = x)
        do_var (str):
            The variable in the given CBN being intervened upon.
            -> In our query example, this would be X
        do_val (int):
            The value that the intervened variable is being forced to.
            -> In our query example, this would be the x in X = x
        out_var (str):
            The outcome / query variable
            -> In our query example, this would be Y
    
    Example:
        # P(Y = 1 | do(X = 0)) = P_{G_X=x}(Y = 1)
        do_x_0_result = compute_query_from_G_x_using_no_do(cbn_do_x, do_var="X", do_val=0, out_var="Y", out_val=1)
    """
    # TODO! Problem 9
    return -1.0

def get_most_likely_obs_choice(cbn: "DiscreteBayesianNetwork", choice_var: str, context: dict[str, int]) -> dict[str, int]:
    """
    Computes argmax_x P(X = x | C = c) for choice variable X and given evidential context C.
    
    Parameters:
        cbn (DiscreteBayesianNetwork):
            The Causal Bayesian Network modeling the system in this exercise.
            [!] This is the pre-interventional model
        choice_var (str):
            The variable whose values we are determining which is the more likely
            choice in the given circumstances.
            -> In our query example, this would be X
        context (dict[str, int]):
            Mapping of evidence variables to their observed values
            -> In our query example, this would be C = c for each C in evidence
    
    Example:
        # What's the most likely treatment for a patient presenting with {"R": 0, "S": 1}?
        # i.e., find argmax_x P(X = x | C = c) with C = {"R": 0, "S": 1}?
        context_result = get_most_likely_obs_choice(cbn, choice_var="X", context={"R": 0, "S": 1})
    """
    # TODO! Problem 10
    return {"X": -1}

def get_best_causal_choice(cbn: "DiscreteBayesianNetwork", choice_var: str, out_var: str, context: dict[str, int]) -> dict[str, int]:
    """
    Computes argmax_x P(Y = 1 | do(X = x) C = c) for choice variable X, evidential context C,
    and outcome variably Y whose "desired" value is Y = 1.
    
    Parameters:
        cbn (DiscreteBayesianNetwork):
            The Causal Bayesian Network modeling the system in this exercise.
            [!] This is the pre-interventional model
        choice_var (str):
            The variable whose values we are determining which is the more likely
            choice in the given circumstances.
            -> In our query example, this would be X
        out_var (str):
            The outcome / query variable
            -> In our query example, this would be Y
        context (dict[str, int]):
            Mapping of evidence variables to their observed values
            -> In our query example, this would be C = c for each C in evidence
    
    Example:
        # What's the best treatment for a patient presenting with {"R": 0, "S": 1}?
        context_result = get_best_causal_choice(cbn, choice_var="X", out_var="Y", context={"R": 0, "S": 1})
    """
    # TODO! Problem 11
    return {"X": -1}
