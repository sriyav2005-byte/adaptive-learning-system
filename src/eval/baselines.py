import numpy as np
import random

class RandomAgent:
    def __init__(self, action_dim):
        self.action_dim = action_dim
        
    def act(self, state):
        """Recommends a random next exercise"""
        return random.randrange(self.action_dim)
        
class DifficultyOnlyAgent:
    def __init__(self, action_dim):
        self.action_dim = action_dim
        
    def act(self, state):
        """
        Recommends the concept that has the lowest mastery,
        focusing solely on current deficiency.
        """
        return np.argmin(state)
