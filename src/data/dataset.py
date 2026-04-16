import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_mock_ednet_data(num_users=100, num_items=100, num_concepts=10, 
                             min_seq_len=20, max_seq_len=200, 
                             output_dir="data"):
    """
    Generates a mock dataset resembling EdNet KT3/KT4.
    Fields: user_id, item_id, concept_id, timestamp, correctness
    """
    np.random.seed(42)
    os.makedirs(output_dir, exist_ok=True)
    
    data = []
    start_time = datetime(2023, 1, 1)
    
    for u in range(1, num_users + 1):
        seq_len = np.random.randint(min_seq_len, max_seq_len)
        current_time = start_time + timedelta(days=np.random.randint(0, 100))
        
        # Simulate different user skill levels
        base_skill = np.random.uniform(0.1, 0.7)
        # Learning rate
        learning_rate = np.random.uniform(0.001, 0.01)
        
        for i in range(seq_len):
            concept_id = np.random.randint(0, num_concepts)
            item_id = (concept_id + 1) * 100 + np.random.randint(1, 10)
            
            # Probability of correct answer increases over time
            prob_correct = min(0.95, base_skill + learning_rate * i)
            correctness = int(np.random.rand() < prob_correct)
            
            data.append({
                "user_id": u,
                "item_id": item_id,
                "concept_id": concept_id,
                "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                "correctness": correctness
            })
            
            # User responds after some time
            current_time += timedelta(minutes=np.random.randint(1, 60))
            
    df = pd.DataFrame(data)
    output_path = os.path.join(output_dir, "mock_ednet.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated mock EdNet data with {len(df)} interactions at {output_path}")
    return df

if __name__ == "__main__":
    generate_mock_ednet_data()
