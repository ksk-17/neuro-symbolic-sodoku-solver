from symbolic_engine import solve
from neural_solver import SudokuValueNet
from data_format import load_dataset, encode_to_tensor
from tqdm import tqdm
import pandas as pd
import torch
import torch.nn as nn

def run_experiment(df: pd.DataFrame, use_neural: bool = False, model: nn.Module = None):
    total_backtracking_steps = 0
    for _, data in tqdm(df.iterrows(), desc="Progress", total=len(df)):
        input, output, difficulty = data['puzzle'], data['solution'], data['difficulty']
        input, output = encode_to_tensor(input), encode_to_tensor(output)
        result, backtracking_steps = solve(input, use_neural=use_neural, model=model)
        total_backtracking_steps += backtracking_steps
    print(f'\nAverage backtracking steps: {total_backtracking_steps/len(df)}')

def test():
    num_rows = 1000
    df = load_dataset(num_rows=num_rows, skip_rows=1000000, shuffle=True)

    print('Running experiement for symbolic solver')
    run_experiment(df, use_neural=False)

    model = SudokuValueNet()
    print('Running experiement for untrained Neural Model')
    run_experiment(df, use_neural=True, model=model)

    model.load_state_dict(torch.load('checkpoints/10000_model_weigths.pth'))
    print('Running experiement for trained Neural Model')
    run_experiment(df, use_neural=True, model=model)


if __name__ == "__main__":
    test()



