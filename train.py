from data_format import load_dataset, encode_to_tensor
from symbolic_engine import solve_one_puzzle_with_logging
from neural_solver import SudokuValueNet, encode_grid, encode_label
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
import time
import multiprocessing as mp
import pandas as pd
from tqdm import tqdm
import ast

def generate_training_examples(num_rows: int, num_workers: int = None):
    df = load_dataset(num_rows=num_rows, skip_rows=0, shuffle=True)
    start_time = time.time()

    train_inputs = [encode_to_tensor(x) for x in df['puzzle']]

    if num_workers is None:
        num_workers = mp.cpu_count()

    with mp.Pool(num_workers) as pool:
        results = list(
            tqdm(
                pool.imap_unordered(solve_one_puzzle_with_logging, train_inputs),
                total=len(train_inputs)
            )
        )

    training_pairs = [
        sample
        for puzzle_data in results
        for sample in puzzle_data
    ]

    train_pairs_df = pd.DataFrame(
        training_pairs,
        columns=['puzzle', 'x', 'y', 'p_value', 'p_values']
    )

    train_pairs_df['puzzle'] = train_pairs_df['puzzle'].apply(
        lambda t: t.detach().cpu().numpy().tolist()
    )
    train_pairs_df.to_csv(f'data/training_pairs_{num_rows}.csv', index=False)
    end_time = time.time()

    print('Training data saved successfully')
    print(f"Time taken: {end_time - start_time:.2f} seconds")

class SodokuValueNetDataset(Dataset):
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        self.df['puzzle'] = self.df['puzzle'].apply(lambda x: torch.tensor(ast.literal_eval(x)))
    
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        record = self.df.iloc[idx]
        grid = record['puzzle']
        return encode_grid(record['puzzle'], record['x'], record['y']), encode_label(record['p_value'])

def custom_collate(batch: List[Tuple[torch.tensor, torch.tensor]]) -> Tuple[torch.tensor, torch.tensor]:
    inputs, labels = zip(*batch)
    stacked_inputs = torch.cat(inputs, dim=0)
    stacked_labels = torch.cat(labels, dim=0)
    return stacked_inputs, stacked_labels
    
def train():
    batch_size = 4
    n_epochs = 48
    lr = 1e-4

    train_ds = SodokuValueNetDataset("data/training_pairs_10000.csv")
    train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=custom_collate)

    model = SudokuValueNet()
    optim = torch.optim.AdamW(params=model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(n_epochs):
        total_loss = 0
        for data in train_loader:
            inputs, labels = data
            logits = model(inputs)
            loss = ce_loss(logits, labels)
            total_loss += loss.item()

            optim.zero_grad()
            loss.backward()
            optim.step()
        print(f'Completed {epoch+1}/{n_epochs}, Avg Loss: {total_loss/len(train_loader)}')

    torch.save(model.state_dict(), 'checkpoints/10000_model_weigths.pth')
    print('Model saved Successfully')

if __name__ == "__main__":
    # generate_training_examples(num_rows=10000)
    train()

