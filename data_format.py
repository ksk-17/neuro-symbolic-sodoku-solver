import torch
import pandas as pd
from typing import Tuple

def load_dataset(data_dir="data/sudoku-3m.csv", num_rows: int = 10000, skip_rows: int = 1000000, shuffle: bool = True):
    df = pd.read_csv(data_dir, nrows=num_rows, skiprows=range(1, skip_rows))
    if not shuffle:
        df = df.sort_values(by=['difficulty'])
    return df

def split_train_test_df(df: pd.DataFrame, train_pct: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    total_len = len(df)
    split_ind = total_len * train_pct
    return df[:split_ind], df[split_ind:]

def encode_to_tensor(data: str) -> torch.tensor:
    assert len(data) == 81, "Invalid data length"

    t = torch.zeros((9, 9), dtype=torch.int8)
    for i in range(81):
        num = 0 if data[i] == '.' else int(data[i])
        t[i//9][i%9] = num
    return t

def load_demo():
    with open('demo.txt', 'r') as f:
        data = f.readlines()
    inputs = []
    for x in data:
        x = x.replace('\n', '')
        t = encode_to_tensor(x)
        inputs.append(t)
    return inputs

if __name__ == '__main__':
    load_dataset()