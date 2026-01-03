import torch
import torch.nn as nn
from typing import List, Tuple

def encode_grid(grid: torch.tensor, row: int, col: int) -> torch.tensor:
    new_grid = torch.zeros((11, 9, 9))
    for i in range(9):
        for j in range(9):
            v = grid[i][j].item()
            if v == 0:
                new_grid[9][i][j] = 1
            else:
                new_grid[v-1][i][j] = 1
    new_grid[10][row][col] = 1 # target cell
    return new_grid.unsqueeze(0) # batch_dim

def encode_label(p_value: int) -> torch.tensor:
    label = torch.zeros(9)
    label[p_value - 1]  = 1
    return label.unsqueeze(0)

class SudokuValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(11, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 9 * 9, 128),
            nn.ReLU(),
            nn.Linear(128, 9) # scores for digits 1-9
        )

    def forward(self, x):
        return self.net(x)
    
def rank_candidates(model: nn.Module, grid: torch.tensor, row: int, col: int, candidates: List[int]):
    x = encode_grid(grid, row, col)
    with torch.no_grad():
        logits = model(x)[0]

    scores = [(v, logits[v-1].item()) for v in candidates]
    scores.sort(key=lambda x: -x[1])
    return [v for v,_ in scores]