import torch
import torch.nn as nn
from typing import List, Tuple
from data_format import load_demo
from neural_solver import rank_candidates
from tqdm import tqdm

training_data = []
backtracking_steps = 0 

def get_possible_values_in_row(row: int, grid: torch.tensor) -> List[int]:
    vals = [False] * 9
    for i in range(9):
        v = grid[row][i].item()
        if v:
            vals[v-1] = True
    p_values = []
    for i in range(9):
        if not vals[i]:
            p_values.append(i+1)
    return p_values

def get_possible_values_in_col(col: int, grid: torch.tensor) -> List[int]:
    vals = [False] * 9
    for i in range(9):
        v = grid[i][col].item()
        if v:
            vals[v-1] = True
    p_values = []
    for i in range(9):
        if not vals[i]:
            p_values.append(i+1)
    return p_values

def get_possible_values_in_subgrid(row: int, col: int, grid: torch.tensor) -> List[int]:
    vals = [False] * 9
    sgr, sgc = row // 3 * 3, col // 3 * 3
    for i in range(3):
        for j in range(3):
            v = grid[sgr+i][sgc+j].item()
            if v:
                vals[v-1] = True
    p_values = []
    for i in range(9):
        if not vals[i]:
            p_values.append(i+1)
    return p_values

def intersection(list1: List[int], list2: List[int]) -> List[int]:
    int_vals = []
    for x in list1:
        if x in list2:
            int_vals.append(x)
    return int_vals

def get_possible_values(row: int, col: int, grid: torch.tensor) -> List[int]:
    r_vals = get_possible_values_in_row(row, grid)
    r_cols = get_possible_values_in_col(col, grid)
    r_sg = get_possible_values_in_subgrid(row, col, grid)
    possible_values = intersection(intersection(r_vals, r_cols), r_sg)
    return possible_values

def value_present_row(val: int, row: int, grid: torch.tensor) -> bool:
    for i in range(9):
        if grid[row][i].item() == val:
            return True
    return False

def value_present_col(val: int, col: int, grid: torch.tensor) -> bool:
    for i in range(9):
        if grid[i][col].item() == val:
            return True
    return False

def value_present_subgrid(val: int, row: int, col: int, grid: torch.tensor) -> bool:
    sgr, sgc = row // 3 * 3, col // 3 * 3
    for i in range(3):
        for j in range(3):
            if grid[sgr+i][sgc+j].item() == val:
                return True
    return False

def isvalid(val: int, row: int, col: int, grid: torch.tensor) -> bool:
    return (not value_present_row(val, row, grid)) and (not value_present_col(val, col, grid)) and (not value_present_subgrid(val, row, col, grid))

def get_possible_cells_in_row(val: int, row: int, grid: torch.tensor) -> List[Tuple[int, int]]:
    p_cells = []
    for i in range(9):
        if grid[row][i].item() == 0 and (not value_present_col(val, i, grid)) and (not value_present_subgrid(val, row, i, grid)):
            p_cells.append((row, i))
    return p_cells

def get_possible_cells_in_col(val: int, col: int, grid: torch.tensor) -> List[Tuple[int, int]]:
    p_cells = []
    for i in range(9):
        if grid[i][col].item() == 0 and (not value_present_row(val, i, grid)) and (not value_present_subgrid(val, i, col, grid)):
            p_cells.append((i, col))
    return p_cells

def get_possible_cells_in_subgrid(val: int, row: int, col: int, grid: torch.tensor) -> List[Tuple[int, int]]:
    p_cells = []
    sgr, sgc = row // 3 * 3, col // 3 * 3
    for i in range(3):
        for j in range(3):
            if grid[sgr+i][sgc+j].item() == 0 and (not value_present_row(val, sgr+i, grid)) and (not value_present_col(val, sgc+j, grid)):
                p_cells.append((sgr+i, sgc+j))
    return p_cells

def assign_value(val: int, row: int, col: int, grid: torch.tensor) -> torch.tensor:
    new_grid = grid.clone()
    new_grid[row][col] = val
    return new_grid

def assign_singles(grid: torch.tensor) -> torch.tensor:
    for i in range(9):
        for j in range(9):
            if grid[i][j].item() == 0:
                p_values = get_possible_values(i, j, grid)
                if len(p_values) == 0:
                    raise ValueError('Contradiction detected')
                
                if len(p_values) == 1:
                    grid = assign_value(p_values[0], i, j, grid)
    return grid

def assign_single_possibles(grid: torch.tensor) -> torch.tensor:
    for i in range(9):
        for j in range(9):
            if grid[i][j].item() == 0:
                p_values = get_possible_values(i, j, grid)

                if len(p_values) == 0:
                    raise ValueError('Contradiction detected')

                for p_value in p_values:
                    p_cells_row = get_possible_cells_in_row(p_value, i, grid)
                    if len(p_cells_row) == 1 and p_cells_row[0] == (i, j):
                        grid = assign_value(p_value, i, j, grid)
                        break

                    p_cells_col = get_possible_cells_in_col(p_value, j, grid)
                    if len(p_cells_col) == 1 and p_cells_col[0] == (i, j):
                        grid = assign_value(p_value, i, j, grid)
                        break

                    p_cells_subgrid = get_possible_cells_in_subgrid(p_value, i, j, grid)
                    if len(p_cells_subgrid) == 1 and p_cells_subgrid[0] == (i, j):
                        grid = assign_value(p_value, i, j, grid)
                        break
    return grid

def propagate(grid: torch.tensor) -> torch.tensor:
    changed = True
    while changed:
        changed = False

        new_grid = assign_singles(grid)
        if not torch.equal(new_grid, grid):
            grid = new_grid
            changed = True

        new_grid = assign_single_possibles(grid)
        if not torch.equal(new_grid, grid):
            grid = new_grid
            changed = True

    return grid

def check_solved_for_row(row: int, grid: torch.tensor) -> bool:
    vals = [False] * 9
    for i in range(9):
        v = grid[row][i].item()
        if v:
            vals[v-1] = True
    for i in range(9):
        if not vals[i]:
            return False
    return True

def check_solved_for_col(col: int, grid: torch.tensor) -> bool:
    vals = [False] * 9
    for i in range(9):
        v = grid[i][col].item()
        if v:
            vals[v-1] = True
    for i in range(9):
        if not vals[i]:
            return False
    return True

def check_solved_for_subgrid(row: int, col: int, grid: torch.tensor) -> bool:
    vals = [False] * 9
    sgr, sgc = row // 3 * 3, col // 3 * 3
    for i in range(3):
        for j in range(3):
            v = grid[sgr+i][sgc+j].item()
            if v:
                vals[v-1] = True
    p_values = []
    for i in range(9):
        if not vals[i]:
            return False
    return True

def solved(grid: torch.tensor) -> torch.tensor:
    for i in range(9):
        if not check_solved_for_row(i, grid):
            return False
    for i in range(9):
        if not check_solved_for_col(i, grid):
            return False
    for i in range(3):
        for j in range(3):
            if not check_solved_for_subgrid(i*3, j*3, grid):
                return False
    return True

def contradiction(grid: torch.tensor) -> bool:
    for i in range(9):
        for j in range(9):
            if grid[i][j].item() == 0:
                p_values = get_possible_values(i, j, grid)
                if len(p_values) == 0:
                    return True
    return False

def select_cell_with_fewest_candidates(grid: torch.Tensor) -> Tuple[int, int]:
    min_value, min_cell = 10, (0, 0)
    for i in range(9):
        for j in range(9):
            if grid[i][j].item() == 0:
                p_values = get_possible_values(i, j, grid)
                if len(p_values) < min_value:
                    min_value = len(p_values)
                    min_cell = (i, j)
    return min_cell

def solve_with_neural_solver(grid: torch.tensor, model: nn.Module) -> torch.tensor:
    grid = propagate(grid)

    is_solved = solved(grid)

    if is_solved:
        return grid
    
    if contradiction(grid):
        return None
    
    # backtracking logic
    (r, c) = select_cell_with_fewest_candidates(grid)
    p_values = get_possible_values(r, c, grid)

    # rank possible values
    ranked_values = rank_candidates(model, grid, r, c, p_values)
    for p_value in ranked_values:
        new_grid = assign_value(p_value, r, c, grid)

        try:
            global backtracking_steps
            backtracking_steps += 1
            result = solve_with_neural_solver(new_grid, model)
        except ValueError:
            continue

        if result is not None:
            return result
        
    return None

def solve_with_symbolic_engine(grid: torch.tensor) -> torch.tensor:
    grid = propagate(grid)

    is_solved = solved(grid)

    if is_solved:
        return grid
    
    if contradiction(grid):
        return None
    
    # backtracking logic
    (r, c) = select_cell_with_fewest_candidates(grid)
    p_values = get_possible_values(r, c, grid)
    for p_value in p_values:
        new_grid = assign_value(p_value, r, c, grid)

        try:
            global backtracking_steps
            backtracking_steps += 1
            result = solve_with_symbolic_engine(new_grid)
        except ValueError:
            continue

        if result is not None:
            return result
        
    return None

# wrapper function
def solve(grid: torch.tensor, use_neural: bool = True, model: nn.Module = None):
    global backtracking_steps
    backtracking_steps = 0
    if use_neural:
        result = solve_with_neural_solver(grid, model)
    else:
        result = solve_with_symbolic_engine(grid)
    return result, backtracking_steps


# solve with logging for training
def solve_with_logging(
    grid: torch.Tensor,
    training_data: List[Tuple[torch.Tensor, int, int, int, List[int]]]
) -> Tuple[torch.Tensor, bool]:
    
    grid = propagate(grid)

    if solved(grid):
        return grid, True

    if contradiction(grid):
        return None, False

    r, c = select_cell_with_fewest_candidates(grid)
    p_values = get_possible_values(r, c, grid)

    for p_value in p_values:
        new_grid = assign_value(p_value, r, c, grid)

        try:
            result, success = solve_with_logging(new_grid, training_data)
        except ValueError:
            continue

        if success:
            training_data.append(
                (grid.clone(), r, c, p_value, p_values)
            )
            return result, True

    return None, False

def solve_one_puzzle_with_logging(input_grid: torch.Tensor) -> List[Tuple[torch.Tensor, int, int, int, list]]:
    training_data: List[Tuple[torch.Tensor, int, int, int, list]] = []
    solve_with_logging(input_grid, training_data)
    return training_data

if __name__ == '__main__':
    inputs = load_demo()
    total_backtracking_steps = 0
    for input in inputs:
        result, backtracking_steps = solve(input, True)
        total_backtracking_steps += backtracking_steps
        is_solved = result != None
        print(f'Solved: {is_solved}, Backtracking steps: {backtracking_steps}')
    print(f'\nAverage backtracking steps: {total_backtracking_steps/len(inputs)}')

