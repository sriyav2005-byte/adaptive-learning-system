import numpy as np

class LearnerCollaborativeFiltering:
    """
    Finds similar learners based on their mastery vectors to enrich representations.
    """
    def __init__(self, k_neighbors=5):
        self.k_neighbors = k_neighbors
        self.user_ids = []
        self.matrix = None
        self.matrix_normalized = None

    def fit(self, user_profiles):
        """
        user_profiles: dictionary mapping user_id to a numpy array representing their current mastery.
        """
        self.user_ids = list(user_profiles.keys())
        self.matrix = np.vstack([user_profiles[uid] for uid in self.user_ids])
        
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.matrix_normalized = self.matrix / norms

    def get_enriched_state(self, current_mastery, current_user_id=None, blend=0.5):
        """
        Given the current mastery vector of a student, finds k similar students
        and returns the blended mastery to use as a collaborative feature.
        """
        if self.matrix_normalized is None or len(self.user_ids) == 0:
            return current_mastery
            
        target_norm = current_mastery / max(np.linalg.norm(current_mastery), 1e-10)
        similarities = np.dot(self.matrix_normalized, target_norm)
        
        if current_user_id is not None and current_user_id in self.user_ids:
            idx = self.user_ids.index(current_user_id)
            similarities[idx] = -np.inf
            
        k = min(self.k_neighbors, len(self.user_ids))
        top_k_indices = similarities.argsort()[-k:][::-1]
        
        similar_masteries = self.matrix[top_k_indices]
        cf_mastery = np.mean(similar_masteries, axis=0)
        return (1 - blend) * current_mastery + blend * cf_mastery
