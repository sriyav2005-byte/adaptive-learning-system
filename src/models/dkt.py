import torch
import torch.nn as nn

class DKT(nn.Module):
    def __init__(self, num_concepts, embed_dim=64, hidden_dim=128):
        super(DKT, self).__init__()
        self.num_concepts = num_concepts
        self.hidden_dim = hidden_dim
        
        # Concept IDs are 1-indexed. Correctness is 0 or 1.
        # We encode an interaction as: concept_id + correctness * num_concepts.
        # Index 0 is reserved for padding. Valid range: 1 to 2 * num_concepts.
        self.embedding = nn.Embedding(2 * num_concepts + 1, embed_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        
        # Output layer predicts mastery (probability of correctness) for all concepts
        self.out = nn.Linear(hidden_dim, num_concepts)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        x: (batch_size, seq_len) tensor of interaction IDs.
        Returns: (batch_size, seq_len, num_concepts) probabilities of correctness.
        """
        # (batch_size, seq_len, embed_dim)
        emb = self.embedding(x)
        
        # (batch_size, seq_len, hidden_dim)
        hidden_out, _ = self.lstm(emb)
        
        # (batch_size, seq_len, num_concepts)
        logits = self.out(hidden_out)
        
        return self.sigmoid(logits)
