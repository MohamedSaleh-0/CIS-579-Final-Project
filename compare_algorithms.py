import argparse
import heapq
import math
import time
from itertools import count
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from generate_training_data import FEATURE_COLUMNS, GridMap, extract_features, load_map


# Four-direction A*. A zero heuristic makes this uniform-cost/Dijkstra search.
def a_star(grid: GridMap, start: tuple[int, int], goal: tuple[int, int], heuristic) -> dict:
    started = time.perf_counter()
    sx, sy = start
    gx, gy = goal

    if not grid.is_passable(sx, sy) or not grid.is_passable(gx, gy):
        return {"path_cost": math.inf, "nodes_expanded": 0, "runtime_ms": 0.0}
    
    if start == goal:
        return {"path_cost": 0, "nodes_expanded": 0, "runtime_ms": 0.0}

    best_g = {(sx, sy): 0}
    sequence = count()
    h0 = max(0.0, float(heuristic(sx, sy)))
    queue = [(h0, h0, next(sequence), sx, sy, 0)]
    moves = ((0, -1), (0, 1), (-1, 0), (1, 0))
    expanded = 0

    while queue:
        _, _, _, x, y, current_g = heapq.heappop(queue)
        if current_g != best_g.get((x, y)):
            continue
        if (x, y) == goal:
            return {"path_cost": current_g, "nodes_expanded": expanded, "runtime_ms": (time.perf_counter() - started) * 1000}

        expanded += 1
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if not grid.is_passable(nx, ny):
                continue

            new_g = current_g + 1
            if new_g < best_g.get((nx, ny), math.inf):
                best_g[(nx, ny)] = new_g
                h = 0.0 if (nx, ny) == goal else max(0.0, float(heuristic(nx, ny)))
                heapq.heappush(queue, (new_g + h, h, next(sequence), nx, ny, new_g))

    return {"path_cost": math.inf, "nodes_expanded": expanded, "runtime_ms": (time.perf_counter() - started) * 1000}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--scenarios", default="output/test_scenarios.csv")
    parser.add_argument("--model", default="output/learned_heuristic.joblib")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    scenarios_path = Path(args.scenarios)
    model_path = Path(args.model)

    scenarios = pd.read_csv(scenarios_path)

    bundle = joblib.load(model_path)

    model = bundle["model"]
    model.n_jobs = 1

    map_cache: dict[str, GridMap] = {}
    rows = []
    for index, item in scenarios.iterrows():
        map_name = str(item["map_name"])
        if map_name not in map_cache:
            map_path = data_dir / Path(map_name)
            map_cache[map_name] = load_map(map_path)
        grid = map_cache[map_name]

        start = (int(item["start_x"]), int(item["start_y"]))
        goal = (int(item["goal_x"]), int(item["goal_y"]))

        dijkstra = a_star(grid, start, goal, lambda _x, _y: 0.0)
        manhattan = a_star(grid, start, goal, lambda x, y: abs(x - goal[0]) + abs(y - goal[1]))

        feature_cache: dict[tuple[int, int], float] = {}

        def learned_h(x: int, y: int) -> float:
            if (x, y) == goal:
                return 0.0
            if (x, y) not in feature_cache:
                values = extract_features(grid, x, y, goal[0], goal[1])
                prediction = float(model.predict(np.asarray([values], dtype=float))[0])
                feature_cache[(x, y)] = max(0.0, prediction)
            return feature_cache[(x, y)]

        learned = a_star(grid, start, goal, learned_h)
        optimal = float(dijkstra["path_cost"])
        if not math.isfinite(optimal):
            continue

        row = {"map_name": map_name, "start_x": start[0], "start_y": start[1], "goal_x": goal[0], "goal_y": goal[1], "optimal_cost": optimal}
        for name, result in (("dijkstra", dijkstra), ("manhattan", manhattan), ("learned", learned)):
            row[f"{name}_path_cost"] = result["path_cost"]
            row[f"{name}_nodes_expanded"] = result["nodes_expanded"]
            row[f"{name}_runtime_ms"] = result["runtime_ms"]
            row[f"{name}_optimal"] = math.isclose(result["path_cost"], optimal)
            row[f"{name}_optimality_ratio"] = result["path_cost"] / optimal if optimal else 1.0
        rows.append(row)
        print(f"[{len(rows)}/{len(scenarios)}] {map_name}: optimal={optimal:g}, Manhattan={manhattan['path_cost']:g}, learned={learned['path_cost']:g}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "comparison_results.csv", index=False)

    summary = []
    for name in ("dijkstra", "manhattan", "learned"):
        summary.append({"algorithm": {"dijkstra": "Dijkstra", "manhattan": "A* Manhattan", "learned": "A* Learned"}[name],
                        "scenarios": len(results),
                        "average_nodes_expanded": results[f"{name}_nodes_expanded"].mean(),
                        "median_runtime_ms": results[f"{name}_runtime_ms"].median(),
                        "average_path_cost": results[f"{name}_path_cost"].mean(),
                        "optimal_path_rate_percent": results[f"{name}_optimal"].mean() * 100})
        
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(output_dir / "comparison_summary.csv", index=False)
    print("\nComparison summary")
    print(summary_frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nResults saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
