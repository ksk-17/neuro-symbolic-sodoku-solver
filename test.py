from symbolic_engine import solve
from data_format import load_dataset, encode_to_tensor
import torch
from tqdm import tqdm

def test():
    df = load_dataset(num_rows=100, shuffle=True)
    total_backtracking_steps = 0
    for _, data in df.iterrows():
        input, output, difficulty = data['puzzle'], data['solution'], data['difficulty']
        input, output = encode_to_tensor(input), encode_to_tensor(output)
        result, backtracking_steps = solve(input, use_neural=False)
        total_backtracking_steps += backtracking_steps
        print(f'Solved: {torch.equal(result, output)}, Difficulty: {difficulty}, Backtracking steps: {backtracking_steps}')
    print(f'\nAverage backtracking steps: {total_backtracking_steps/len(df)}')

if __name__ == "__main__":
    test()



