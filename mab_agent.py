'''
mab_agent.py

Agent specifications implementing Action Selection Rules covered
during the lectures... plus some opportunities to explore your
implementations!
'''

from pgmpy.inference.CausalInference import CausalInference # type: ignore
from pgmpy.models import DiscreteBayesianNetwork # type: ignore
import numpy as np
import random
import itertools

# ----------------------------------------------------------------
# MAB Agent Superclasses
# ----------------------------------------------------------------

# TODO: Problem 12 - Replace with your Ass-1 Implementation!
class MABAgent:
    '''
    MAB Agent superclass designed to abstract common components
    between individual bandit player subclasses (below)
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int]):
        '''
        Initializes a new MABAgent given the list of decision variables it must choose
        at each round, and their corresponding cardinalities (i.e., how many values each
        has). Use this to initialize any attributes needed.
        
        Parameters:
            dec_vars (list[str]):
                The list of decision variables that your agent must choose from at
                each round of the MAB game
            dec_cards (list[int]):
                The list of decision variable cardinalities (i.e., how many values
                the variable can obtain through your choice), with each index
                corresponding to the variable's index in dec_vars
        
        [!] Each decision variable has choices in the range of their cardinality, e.g.,
        dec_vars =  ["X1", "X2"]
        dec_cards = [2, 4]
        => X1 has values {0, 1} and X2 has values {0, 1, 2, 3}
        
        [!] WARNING: For any given simulation, an agent is created ONCE and persists
        for ALL Monte Carlo repetitions, but will have its clear_history method called
        between rounds. Your agent should not remember anything between Monte Carlo
        repetitions.
        '''
        self.dec_vars = dec_vars
        self.dec_cards = dec_cards
        
        # [!] TODO: Add whatever attributes or other initialization necessary here!
        
    def give_feedback (self, a_t: dict[str, int], r_t: int) -> None:
        '''
        After your agent's choice a_t has been made in a given trial t, this method
        is called by the environment to tell you if you received a reward r_t or not.
        Used to update your agent's history following its choices.
        
        Parameters:
            a_t (dict[str, int]):
                A decision mapping of variable mapped to its chosen value, e.g.,
                {"X": 0}
            r_t (int):
                The Bernoulli (i.e., {0, 1}) reward associated with your choice
                for this round.
        
        [!] This method is called FOR you and should never be called internally
        
        [!] It's up to YOU to determine your history's data structure and how it's updated
        '''
        # [!] TODO: Change this to record any feedback from each trial!
        return
        
    def give_contextual_feedback (self, a_t: dict[str, int], c_t: dict[str, int], r_t: int) -> None:
        '''
        See @give_feedback, with the single addition of one parameter for the
        Contextual MAB problem:
        
        Added Parameters:
            c_t (dict[str, int]):
                The map of context variables and their observed values that were
                provided to the contextual_choose method before your agent made its
                decision, e.g., {"Z": 0, "W": 1}
        
        In this method, c_t is given, which represent pre-action covariates available to
        the agent through which to make more situation-specific choices. In an advertising
        context, these might be attributes like c_t = {"age": 21, "home_state": 31, ...}
        Since these were provided when your agent made its choice, it should remember those
        in some way.
        
        In other words, this method would behave exactly the same as give_feedback if
        c_t were the empty dictionary, but I've tried having just this method in the past
        and it was too confusing, so here we are!
        '''
        # [!] TODO: Change this to record any contextual feedback from each trial! 
        return
    
    def clear_history(self) -> None:
        '''
        Resets your agent's history between simulations.
        
        [!] No information is allowed to transfer between each of the N
        Monte Carlo repetitions.
        
        [!] Called by the environment following a Monte Carlo repetition, but you
        MAY also call this method, e.g., during your constructor, or override it
        in subclasses below.
        '''
        # [!] TODO: IF you want to specify this behavior for all bandit
        # variants, you can do so here or override this in each of
        # the subclasses that follow
        return
    
    def choose(self) -> dict[str, int]:
        '''
        The choose method is called by the environment when it is time for the agent to
        make a decision, i.e., a choice of values for each decision variable.
        
        [!] Default behavior for the MABAgent superclass when asked to provide a choice:
        simply chooses at random. Should be overridden in MABAgent subclasses depending
        on the Action Selection Rule being implemented.
        
        Returns:
            dict[str, int]:
                The decision map representing your agent's choice at the current round,
                e.g., {"X": 0}
        '''
        return self._get_random_choice()
    
    def contextual_choose(self, c_t: dict[str, int]) -> dict[str, int]:
        '''
        See @choose, but with the addition of a context mapping to provide the state of
        pre-choice variables c_t that may be relevant to your agent's decision.
        
        In this method, c_t represents pre-action covariates available to
        the agent through which to make more situation-specific choices. In an advertising
        context, these might be attributes like c_t = {"age": 21, "home_state": 31, ...}
        
        Added Parameters:
            c_t (dict[str, int]):
                The map of context variables and their observed values that were
                provided to the contextual_choose method before your agent makes its
                decision, e.g., {"Z": 0, "W": 1}
        '''
        return self._get_random_choice()
    
    def _get_random_choice(self) -> dict[str, int]:
        '''
        See @choose, this helper will return a random action from amongst those possible.
        '''
        return {self.dec_vars[ind]: random.randrange(self.dec_cards[ind]) for ind in range(len(self.dec_vars))}
    
    # TODO: Any other methods you'd like to add to the superclass that can then be called
    # in any of the following bandit subclasses
        

# ----------------------------------------------------------------
# MAB Agent Subclasses
# ----------------------------------------------------------------

# TODO: Problem 12 - Replace with your Ass-1 Implementation!
class TSAgent(MABAgent):
    '''
    Thompson Sampling bandit player that self-adjusts exploration
    vs. exploitation by sampling arm qualities from successes
    summarized by a corresponding beta distribution
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int]):
        '''
        See @MABAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        '''
        MABAgent.__init__(self, dec_vars, dec_cards)
        
    def choose(self) -> dict[str, int]:
        '''
        See @MABAgent.choose
        
        This particular subclass overriding of the choose method performs the following:
        - The Thompson Sampling / Bayesian Update Rule ASR
        '''
        # [!] TODO: Implement this agent's ASR and replace its current implementation
        # that simply chooses arms at random
        return self._get_random_choice()

# TODO: Problem 12 - Replace with your Ass-1 Implementation!
class ContextualAgent(MABAgent):
    '''
    Custom agent that plays the Contextual MAB game, accepting some
    context covariates c_t before each decision.
    
    [!] Still inherits from MABAgent, but you may wish to override
    parts of the superclass' constructor like the history attribute!
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int], context_vars: list[str], context_cards: list[int]):
        '''
        See @MABAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        
        Added Parameters from Superclass:
            context_vars (list[str]):
                A list of context variables that are available to the agent to make their
                decision at each trial, e.g., ["W", "S"]
            context_cards (list[int]):
                A list of variable cardinalities belonging to each context variable by
                index in which they appear in context_vars.
        '''
        MABAgent.__init__(self, dec_vars, dec_cards)
    
    def contextual_choose (self, c_t: dict[str, int]) -> dict[str, int]:
        '''
        See @MABAgent.contextual_choose
        '''
        # [!] TODO: Implement this agent's ASR and replace its current implementation
        # that simply chooses arms at random
        return self._get_random_choice()
    

# TODO: Problem 13 - Implement the ContextualSubsetAgent as described in the spec!
class ContextualSubsetAgent(ContextualAgent):
    '''
    Custom agent that plays the Contextual MAB game, accepting some
    context covariates c_t before each decision, but only some of
    which may feature into this *selective* agent's decisions!
    
    [!] Still inherits from ContextualAgent, but you may wish to override
    parts of the superclass' constructor or other methods!
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int], context_vars: list[str], context_cards: list[int], ignore_contexts: list[str]):
        '''
        See @ContextualAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        
        Added Parameters on top of those in Superclass:
            context_vars (list[str]):
                A list of context variables that are available to the agent to make their
                decision at each trial, e.g., ["W", "S"]
            context_cards (list[int]):
                A list of variable cardinalities belonging to each context variable by
                index in which they appear in context_vars.
            ignore_contexts: (list[str]):
                A list of context variable names that can be excluded on causal grounds.
                Variables specified here should not be conditioned on while either making
                an action choice nor when getting feedback.
        
        Example:
            context_vars = ["A", "B", "C"]
            ignore_contexts = ["B"]
            
            When making a Greedy choice / getting feedback, only use contexts "A" and "C"
        '''
        # TODO - Problem 13
        return
    
    def give_contextual_feedback(self, a_t: dict[str, int], c_t: dict[str, int], r_t: int) -> None:
        '''
        See @ContextualAgent.give_contextual_feedback
        
        This method behaves the same way except only storing a subset of contexts as
        specified in the ContextualSubsetAgent's constructor.
        '''
        # TODO - Problem 13
        return
        
    def contextual_choose (self, c_t: dict[str, int]) -> dict[str, int]:
        '''
        See @MABAgent.contextual_choose
        
        This method behaves the same way except only choosing the best action from 
        a subset of contexts as specified in the ContextualSubsetAgent's constructor.
        '''
        # TODO - Problem 13
        return self._get_random_choice()


# TODO: Problem 14 - Implement the CausalContextualAgent as described in the spec!
class CausalContextualAgent(ContextualAgent):
    '''
    Custom agent that plays the Contextual MAB game, accepting some
    context covariates c_t before each decision. The way in which these
    covariates will be employed should follow causal decision theory,
    i.e., to choose via:
    
    a_t = argmax_a P(Y | do(a), c_t)
    
    [!] Still inherits from ContextualAgent, but you may wish to override
    parts of the superclass' constructor or other methods!
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int], context_vars: list[str], context_cards: list[int], outcome_var: str, cbn: "DiscreteBayesianNetwork"):
        '''
        See @ContextualSubsetAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        
        Added Parameters on top of those in Superclass:
            cbn: (DiscreteBayesianNetwork):
                A Causal Bayesian Network (CBN) composing the structure and semantics
                of the Contextual MAB setting under study.
        '''
        # TODO - Problem 14
        return
    
    def give_contextual_feedback(self, a_t: dict[str, int], c_t: dict[str, int], r_t: int) -> None:
        '''
        [!] Note: this method will have no effect on the causal agent, which is operating from
        already-collected data, so leave this method as-is
        '''
        # NO NEED TO MODIFY!
        return
    
    def contextual_choose (self, c_t: dict[str, int]) -> dict[str, int]:
        '''
        See @MABAgent.contextual_choose
        
        Makes the best action choice under the current context c_t using Causal Decision Theory,
        i.e., chooses:
        
            a_t = argmax_a P(Y = 1 | do(a), z_t)
        
            Where:
                Y = 1 is the desired outcome whose probability we are trying to maximize
                do(a) is the best intervention
                z_t is a causally-admissible selection of evidential covariates chosen from the given contexts c_t
        '''
        # TODO - Problem 14
        return self._get_random_choice()


class ObservationalContextualAgent(ContextualAgent):
    '''
    Custom agent that plays the Contextual MAB game, accepting some
    context covariates c_t before each decision. The way in which these
    covariates will be employed should follow evidential decision theory,
    i.e., to choose via:
    
    a_t = argmax_a P(Y | a, c_t)
    
    [!] Still inherits from ContextualAgent, but you may wish to override
    parts of the superclass' constructor or other methods!
    '''
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int], context_vars: list[str], context_cards: list[int], outcome_var: str, cbn: "DiscreteBayesianNetwork"):
        '''
        See @ContextualSubsetAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        
        Added Parameters on top of those in Superclass:
            cbn: (DiscreteBayesianNetwork):
                A Causal Bayesian Network (CBN) composing the structure and semantics
                of the Contextual MAB setting under study.
        '''
        # TODO - Problem 14 (likely same as your CausalContextualAgent above)
        return
    
    def give_contextual_feedback(self, a_t: dict[str, int], c_t: dict[str, int], r_t: int) -> None:
        '''
        [!] Note: this method will have no effect on the causal agent, which is operating from
        already-collected data, so leave this method as-is
        '''
        # NO NEED TO MODIFY!
        return
    
    def contextual_choose (self, c_t: dict[str, int]) -> dict[str, int]:
        '''
        See @MABAgent.contextual_choose
        
        Makes the best action choice under the current context c_t using Evidential Decision Theory,
        i.e., chooses:
        
            a_t = argmax_a P(Y = 1 | a, z_t)
        
            Where:
                Y = 1 is the desired outcome whose probability we are trying to maximize
                a is the best choice determined *observationally* (incorrect in this context but used to compare to causal agent)
                z_t is a causally-admissible selection of evidential covariates chosen from the given contexts c_t
        '''
        # TODO - Problem 14
        return self._get_random_choice()


# ----------------------------------------------------------------
# GIVEN Agents (DO NOT MODIFY)
# ----------------------------------------------------------------

class ContextBlindAgent(TSAgent):
    
    def __init__ (self, dec_vars: list[str], dec_cards: list[int], context_vars: list[str], context_cards: list[int]):
        '''
        See @MABAgent.__init__
        
        Can be used to initialize any other attributes needed for this agent's ASR.
        
        Added Parameters from Superclass:
            context_vars (list[str]):
                A list of context variables that are available to the agent to make their
                decision at each trial, e.g., ["W", "S"]
            context_cards (list[int]):
                A list of variable cardinalities belonging to each context variable by
                index in which they appear in context_vars.
        '''
        TSAgent.__init__(self, dec_vars, dec_cards)
    
    def give_contextual_feedback(self, a_t: dict[str, int], c_t: dict[str, int], r_t: int) -> None:
        '''
        See @MABAgent.give_contextual_feedback
        '''
        self.give_feedback(a_t, r_t)
        