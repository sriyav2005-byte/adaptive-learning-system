import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import os

REQUIRED_COLUMNS = {"user_id", "concept_id", "timestamp", "correctness"}

class EdNetSequenceDataset(Dataset):
    def __init__(self, df, num_concepts=10, max_seq_len=200):
        # Build sequences mapping user_id to list of tuples (concept_id, correctness)
        self.users = df['user_id'].unique()
        self.sequences = []
        
        for u in self.users:
            user_data = df[df['user_id'] == u].sort_values('timestamp')
            seq = []
            for _, row in user_data.iterrows():
                c_id = int(row['concept_id'])
                corr = int(row['correctness'])
                seq.append((c_id, corr))
            self.sequences.append(seq)
            
        self.num_concepts = num_concepts
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if len(seq) > self.max_seq_len:
            seq = seq[-self.max_seq_len:]
            
        x = np.zeros(self.max_seq_len, dtype=np.int64)
        target_ids = np.zeros(self.max_seq_len, dtype=np.int64)
        target_correctness = np.zeros(self.max_seq_len, dtype=np.float32)
        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        
        for i in range(len(seq) - 1):
            c_id, corr = seq[i]
            next_c_id, next_corr = seq[i+1]
            
            interaction = c_id + corr * self.num_concepts + 1
            x[i] = interaction
            target_ids[i] = next_c_id
            target_correctness[i] = next_corr
            mask[i] = 1.0
            
        return torch.LongTensor(x), torch.LongTensor(target_ids), torch.FloatTensor(target_correctness), torch.FloatTensor(mask)

def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["user_id"] = df["user_id"].astype(int)
    df["concept_id"] = df["concept_id"].astype(int)
    df["correctness"] = df["correctness"].astype(int).clip(0, 1)
    return df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

def load_interactions_dataframe(csv_path: str | None = None) -> pd.DataFrame:
    candidates = []
    if csv_path:
        candidates.append(Path(csv_path))
    env_path = os.getenv("EDNET_DATA_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("data/ednet.csv"),
            Path("data/interactions.csv"),
            Path("data/mock_ednet.csv"),
        ]
    )
    for path in candidates:
        if path.exists():
            return _normalize_dataframe(pd.read_csv(path))
    raise FileNotFoundError(
        "No dataset found. Set EDNET_DATA_PATH or place a CSV in data/ednet.csv."
    )

def get_dataloader(csv_path=None, batch_size=32, num_concepts=10, max_seq_len=200, df=None):
    if df is None:
        df = load_interactions_dataframe(csv_path)
    else:
        df = _normalize_dataframe(df)
    dataset = EdNetSequenceDataset(df, num_concepts, max_seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
