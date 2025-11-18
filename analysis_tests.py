from pgmpy.models import DiscreteBayesianNetwork # type: ignore
from pgmpy.factors.discrete import TabularCPD # type: ignore
from pgmpy.base import DAG # type: ignore
from pgmpy.inference.CausalInference import CausalInference # type: ignore
from mab_tests import get_advanced_context_sim
from mab_tests import get_advanced_exp_context_sim
from mab_sim import *
from statistics import mean
from analysis import *
import unittest
import pytest

QUERY_ERR = "[X] Your query is returning an incorrect value"

# ----------------------------------------------------------------
# Unit Tests
# ----------------------------------------------------------------

class AnalysisTests(unittest.TestCase):
    """
    Unit tests for validating the causal inference analysis functionality.
    """
    
    def test_compute_query_from_G_using_do(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        
        # Observational / pre-interventional model
        cbn = sim_model.model
        
        do_x_0_result = compute_query_from_G_using_do(cbn, do_var="X", do_val=0, out_var="Y", out_val=1)
        do_x_1_result = compute_query_from_G_using_do(cbn, do_var="X", do_val=1, out_var="Y", out_val=1)
        self.assertAlmostEqual(0.526, do_x_0_result, delta=0.01, msg=QUERY_ERR)
        self.assertAlmostEqual(0.614, do_x_1_result, delta=0.01, msg=QUERY_ERR)
        
    def test_compute_query_from_G_using_adjustment(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        
        # Observational / pre-interventional model
        cbn = sim_model.model
        
        do_x_0_result = compute_query_from_G_using_adjustment(cbn, do_var="X", do_val=0, out_var="Y", out_val=1)
        do_x_1_result = compute_query_from_G_using_adjustment(cbn, do_var="X", do_val=1, out_var="Y", out_val=1)
        self.assertAlmostEqual(0.526, do_x_0_result, delta=0.01, msg=QUERY_ERR)
        self.assertAlmostEqual(0.614, do_x_1_result, delta=0.01, msg=QUERY_ERR)
        
    def test_compute_query_from_G_x_using_no_do(self) -> None:
        sim_model_exp, dag_exp, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_exp_context_sim()
        
        # Experimental / post-intervention model, do(X)
        cbn_do_x = sim_model_exp.model
        
        do_x_0_result = compute_query_from_G_x_using_no_do(cbn_do_x, do_var="X", do_val=0, out_var="Y", out_val=1)
        do_x_1_result = compute_query_from_G_x_using_no_do(cbn_do_x, do_var="X", do_val=1, out_var="Y", out_val=1)
        self.assertAlmostEqual(0.526, do_x_0_result, delta=0.01, msg=QUERY_ERR)
        self.assertAlmostEqual(0.614, do_x_1_result, delta=0.01, msg=QUERY_ERR)
    
    def test_get_most_likely_obs_choice(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        
        # Observational / pre-interventional model
        cbn = sim_model.model
        
        no_context_result = get_most_likely_obs_choice(cbn, choice_var="X", context=dict())
        context_result = get_most_likely_obs_choice(cbn, choice_var="X", context={"R": 0, "S": 1})
        self.assertEqual({"X": 0}, no_context_result)
        self.assertEqual({"X": 1}, context_result)
    
    def test_get_best_causal_choice(self) -> None:
        sim_model, dag, dec_vars, dec_card, context_vars, context_card, out_vars = get_advanced_context_sim()
        
        # Observational / pre-interventional model
        cbn = sim_model.model
        
        no_context_result = get_best_causal_choice(cbn, choice_var="X", out_var="Y", context=dict())
        context_result = get_best_causal_choice(cbn, choice_var="X", out_var="Y", context={"R": 0, "S": 1})
        self.assertEqual({"X": 1}, no_context_result)
        self.assertEqual({"X": 1}, context_result)
        
        
if __name__ == '__main__':
    unittest.main()