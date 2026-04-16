import gymnasium as gym
from gymnasium import spaces
import numpy as np

class EdNetEnv(gym.Env):
    """
    RL Environment for learning path recommendation with IRT-based dynamics.
    State: the enriched mastery vector (from DKT + CF).
    Action: the concept_id to recommend next.
    Reward: Expected learning gain based on probabilisitic item response.
    """
    def __init__(self, num_concepts=10, max_steps=20):
        super(EdNetEnv, self).__init__()
        self.num_concepts = num_concepts
        self.max_steps = max_steps
        
        # State: mastery score [0, 1] for each concept
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(num_concepts,), dtype=np.float32)
        
        # Action: choose one concept index (0 to num_concepts-1)
        self.action_space = spaces.Discrete(num_concepts)
        
        # Simulated properties of concepts
        self.concept_difficulties = np.linspace(-1.5, 1.5, num_concepts)
        self.forgetting_rates = np.linspace(0.01, 0.04, num_concepts)
        self.practice_counts = np.zeros(num_concepts, dtype=np.float32)
        
        self.state = None
        self.step_count = 0

    def get_prob_correct(self, ability, difficulty):
        """Standard IRT Probability Model"""
        return 1.0 / (1.0 + np.exp(-(ability - difficulty)))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Initialize starting absolute ability (which translates to mastery) randomly
        self.ability = np.random.normal(0, 1.0, size=(self.num_concepts,)).astype(np.float32)
        
        # Calculate derived mastery probabilty map
        self.state = self.get_prob_correct(self.ability, self.concept_difficulties)
        self.practice_counts[:] = 0
        self.step_count = 0
        return self.state, {}

    def step(self, action):
        old_avg = np.mean(self.state)
        
        difficulty = self.concept_difficulties[action]
        success_prob = self.state[action]
        
        # Probabilistic interaction simulation:
        correct = np.random.random() < success_prob
        
        # Diminishing returns for repeatedly drilling the same concept
        repeat_penalty = 1.0 / (1.0 + self.practice_counts[action] * 0.25)
        # Harder items produce higher gain on success and larger penalty on failure
        k_factor = 0.35 + 0.1 * abs(difficulty)
        outcome = int(correct) - success_prob
        update = k_factor * outcome * repeat_penalty
        self.ability[action] += update
        self.practice_counts[action] += 1
        
        # Positive Transfer to Adjacent Nodes
        if action > 0:
            self.ability[action-1] += update * 0.1
        if action < self.num_concepts - 1:
            self.ability[action+1] += update * 0.1
            
        # Simulate forgetting on non-practiced concepts
        self.ability -= self.forgetting_rates * (0.08 + 0.02 * self.step_count / self.max_steps)
        # Correct the actively practiced one to not decay instantly
        self.ability[action] += self.forgetting_rates[action] * 0.1
            
        # Re-derive state mappings
        self.state = self.get_prob_correct(self.ability, self.concept_difficulties)
        
        new_avg = np.mean(self.state)
        
        # Reward balances average mastery gains, success, and anti-repetition
        gain_reward = (new_avg - old_avg) * 12.0
        success_reward = 0.2 * int(correct) * (1.0 + max(difficulty, 0))
        novelty_reward = 0.15 * repeat_penalty
        reward = gain_reward + success_reward + novelty_reward
        
        self.step_count += 1
        done = self.step_count >= self.max_steps
        
        return self.state, float(reward), done, False, {"correct": correct}
