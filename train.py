from data_format import load_dataset, encode_to_tensor
from symbolic_engine import collect_train_data
from neural_solver import SudokuValueNet, encode_grid, encode_label
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
from tqdm import tqdm

class SodokuValueNetDataset(Dataset):
    def __init__(self, inputs: List[Tuple[torch.tensor, int, int, int, List[int]]]):
        self.inputs = inputs
    
    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        record = self.inputs[idx]
        return encode_grid(record[0], record[1], record[2]), encode_label(record[3])

def custom_collate(batch: List[Tuple[torch.tensor, torch.tensor]]) -> Tuple[torch.tensor, torch.tensor]:
    inputs, labels = zip(*batch)
    stacked_inputs = torch.cat(inputs, dim=0)
    stacked_labels = torch.cat(labels, dim=0)
    return stacked_inputs, stacked_labels
    
def train():
    df = load_dataset(num_rows=1000, skip_rows=0, shuffle=True)
    train_inputs = [encode_to_tensor(x) for x in df['puzzle']]
    training_data = collect_train_data(train_inputs)
    train_ds = SodokuValueNetDataset(training_data)
    train_loader = DataLoader(train_ds, batch_size=4, collate_fn=custom_collate)

    model = SudokuValueNet()
    optim = torch.optim.AdamW(params=model.parameters(), lr=1e-4)
    ce_loss = nn.CrossEntropyLoss()

    model.train()

    for idx, data in tqdm(enumerate(train_loader), desc="Progress", total=len(train_loader)):
        inputs, labels = data
        logits = model(inputs)
        loss = ce_loss(logits, labels)
        if idx%50:
            print(f'Completed {idx+1}/{len(train_loader)}, Loss: {loss.item()}')

        optim.zero_grad()
        loss.backward()
        optim.step()

if __name__ == "__main__":
    train()




