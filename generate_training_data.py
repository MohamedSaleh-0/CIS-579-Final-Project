import argparse
import heapq
import random
from pathlib import Path
import numpy as np
import pandas as pd

WALKABLE_TILES = {".", "G"}

KNOWN_TILES = {".", "G",                 # Walkable
               "@", "O", "T", "S", "W"}  # Treated as obstacles

FEATURE_COLUMNS = ["dx", "dy", "manhattan_distance", "map_width", "map_height",
                    "global_obstacle_density", "bounding_box_obstacle_density",
                    "horizontal_then_vertical_blocked_fraction",
                    "vertical_then_horizontal_blocked_fraction",
                    "current_3x3_obstacle_density", "goal_3x3_obstacle_density",
                    "current_5x5_obstacle_density", "goal_5x5_obstacle_density",
                    "dx_normalized", "dy_normalized"]

META_COLUMNS = ["map_name", "current_x", "current_y", "goal_x", "goal_y"]
TARGET_COLUMN = "remaining_cost"


# A .map converted to a grid: True means walkable, False means obstacle.
class GridMap:

    def __init__(self, walkable: np.ndarray, source: Path):
        self.walkable = walkable.astype(bool)
        self.height, self.width = self.walkable.shape
        self.source = source

        blocked = (~self.walkable).astype(np.int64)
        self.integral = np.pad(blocked.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        self.global_obstacle_density = float(blocked.mean())

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_passable(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and bool(self.walkable[y, x])

    def blocked_rectangle(self, x1: int, y1: int, x2: int, y2: int) -> int:
        x1, x2 = sorted((max(0, x1), min(self.width - 1, x2)))
        y1, y2 = sorted((max(0, y1), min(self.height - 1, y2)))

        if x1 > x2 or y1 > y2:
            return 0
        p = self.integral

        return int(p[y2 + 1, x2 + 1] - p[y1, x2 + 1] - p[y2 + 1, x1] + p[y1, x1])

    def blocked_row(self, y: int, x1: int, x2: int) -> int:
        if not 0 <= y < self.height:
            return 0
        
        lo = max(0, min(x1, x2))
        hi = min(self.width - 1, max(x1, x2))

        if lo > hi:
            return 0
        
        return self.blocked_rectangle(lo, y, hi, y)

    def blocked_col(self, x: int, y1: int, y2: int) -> int:
        if not 0 <= x < self.width:
            return 0
        
        lo = max(0, min(y1, y2))
        hi = min(self.height - 1, max(y1, y2))

        if lo > hi:
            return 0
        
        return self.blocked_rectangle(x, lo, x, hi)

    def walkable_cells(self) -> list[tuple[int, int]]:
        ys, xs = np.where(self.walkable)
        return list(zip(xs.tolist(), ys.tolist()))



# Load a .map file and convert it into a grid.
def load_map(path: str | Path) -> GridMap:
    path = Path(path)

    lines = path.read_text(encoding="ascii").splitlines()

    header = {}
    map_start = None

    for i, line in enumerate(lines):
        if line.strip().lower() == "map":
            map_start = i + 1
            break

        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            header[parts[0].lower()] = parts[1]

    if map_start is None:
        raise ValueError(f"Missing map header in {path}")

    width = int(header["width"])
    height = int(header["height"])

    rows = [line.strip() for line in lines[map_start:map_start + height]]

    if len(rows) != height:
        raise ValueError(f"Incorrect map height in {path}")

    if any(len(row) != width for row in rows):
        raise ValueError(f"Incorrect map width in {path}")

    tiles = set("".join(rows))
    unknown = tiles - KNOWN_TILES

    if unknown:
        raise ValueError(f"Unknown map characters in {path}: {unknown}")

    # Convert characters into a Boolean grid.
    # True = walkable, False = obstacle.
    walkable = np.array([[tile in WALKABLE_TILES for tile in row] for row in rows], dtype=bool)

    if not walkable.any():
        raise ValueError(f"No walkable cells found in {path}")

    return GridMap(walkable, path)


# Exact four-direction distance from one goal to every reachable cell.
def dijkstra_distances(grid: GridMap, goal: tuple[int, int]) -> np.ndarray:
    gx, gy = goal
    distances = np.full((grid.height, grid.width), np.inf, dtype=np.float64)

    if not grid.is_passable(gx, gy):
        return distances

    distances[gy, gx] = 0
    queue = [(0, gx, gy)]
    moves = ((0, -1), (0, 1), (-1, 0), (1, 0))

    while queue:
        cost, x, y = heapq.heappop(queue)

        if cost != distances[y, x]:
            continue

        for dx, dy in moves:
            nx, ny = x + dx, y + dy

            if grid.is_passable(nx, ny) and cost + 1 < distances[ny, nx]:
                distances[ny, nx] = cost + 1
                heapq.heappush(queue, (cost + 1, nx, ny))

    return distances


def _local_density(grid: GridMap, x: int, y: int, radius: int) -> float:
    x1, x2 = max(0, x - radius), min(grid.width - 1, x + radius)
    y1, y2 = max(0, y - radius), min(grid.height - 1, y + radius)
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    return grid.blocked_rectangle(x1, y1, x2, y2) / area


def extract_features(grid: GridMap, x: int, y: int, gx: int, gy: int) -> list[float]:
    dx, dy = abs(gx - x), abs(gy - y)
    manhattan = dx + dy

    box_area = (dx + 1) * (dy + 1)
    box_blocked = grid.blocked_rectangle(min(x, gx), min(y, gy), max(x, gx), max(y, gy))
    box_density = box_blocked / box_area

    horizontal_first = grid.blocked_row(y, x, gx)
    if dy:
        horizontal_first += max(0, grid.blocked_col(gx, y, gy) - int(not grid.is_passable(gx, y)))

    vertical_first = grid.blocked_col(x, y, gy)
    if dx:
        vertical_first += max(0, grid.blocked_row(gy, x, gx) - int(not grid.is_passable(x, gy)))

    route_steps = max(1, manhattan)

    return [float(dx), float(dy), float(manhattan), float(grid.width), float(grid.height),
            grid.global_obstacle_density, float(box_density),
            horizontal_first / route_steps, vertical_first / route_steps,
            _local_density(grid, x, y, 1), _local_density(grid, gx, gy, 1),
            _local_density(grid, x, y, 2), _local_density(grid, gx, gy, 2),
            dx / max(1, grid.width - 1), dy / max(1, grid.height - 1)]


def make_row(map_name: str, grid: GridMap, x: int, y: int, gx: int, gy: int, cost: float) -> dict:
    row = dict(zip(FEATURE_COLUMNS, extract_features(grid, x, y, gx, gy)))
    row.update({"map_name": map_name,
                "current_x": x, "current_y": y,
                "goal_x": gx, "goal_y": gy,
                TARGET_COLUMN: int(cost)})
    return row


def generate(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    map_paths = sorted(data_dir.rglob("*.map"))

    if len(map_paths) < 2:
        raise ValueError("At least two .map files are required.")

    rng = random.Random(args.seed)
    rng.shuffle(map_paths)
    test_count = max(1, min(len(map_paths) - 1, round(len(map_paths) * args.test_fraction)))

    test_paths = map_paths[:test_count]
    train_paths = map_paths[test_count:]
    data_root = data_dir.resolve()

    train_rows: list[dict] = []
    test_rows: list[dict] = []
    test_scenarios: list[dict] = []
    split_lines = ["Training maps:"]

    for split_name, paths in (("train", train_paths), ("test", test_paths)):
        destination = train_rows if split_name == "train" else test_rows

        for map_path in sorted(paths):
            grid = load_map(map_path)
            map_name = map_path.resolve().relative_to(data_root).as_posix()
            cells = grid.walkable_cells()

            goals = rng.sample(cells, min(args.goals_per_map, len(cells)))
            print(f"[{split_name}] {map_name}: {grid.width}x{grid.height}, {len(cells):,} walkable pixels, {grid.global_obstacle_density:.1%} obstacles")
            split_lines.append(f"  {map_name}")

            for goal_number, (gx, gy) in enumerate(goals):
                distances = dijkstra_distances(grid, (gx, gy))
                reachable_y, reachable_x = np.where(np.isfinite(distances))
                reachable = list(zip(reachable_x.tolist(), reachable_y.tolist()))
                starts = [cell for cell in reachable if cell != (gx, gy)]

                if not starts:
                    continue

                sampled_starts = rng.sample(starts, min(args.samples_per_goal, len(starts)))
                for x, y in sampled_starts:
                    destination.append(make_row(map_name, grid, x, y, gx, gy, distances[y, x]))

                if split_name == "test":
                    remaining = max(0, args.test_scenarios_per_map - sum(1 for item in test_scenarios if item["map_name"] == map_name))

                    if remaining:
                        scenario_starts = rng.sample(starts, min(remaining, len(starts)))

                        for x, y in scenario_starts:
                            test_scenarios.append({"map_name": map_name, "start_x": x, "start_y": y, "goal_x": gx, "goal_y": gy})

            print(f"  Generated {sum(1 for row in destination if row['map_name'] == map_name):,} rows")

    columns = META_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]
    pd.DataFrame(train_rows, columns=columns).to_csv(output_dir / "train.csv", index=False)
    pd.DataFrame(test_rows, columns=columns).to_csv(output_dir / "test.csv", index=False)
    pd.DataFrame(test_scenarios).to_csv(output_dir / "test_scenarios.csv", index=False)
    split_lines.extend(["", "Testing maps:"])
    split_lines.extend(f"  {p.resolve().relative_to(data_root).as_posix()}" for p in sorted(test_paths))
    (output_dir / "map_split.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")

    print(f"Training examples: {len(train_rows):,}")
    print(f"Testing examples:  {len(test_rows):,}")
    print(f"Path comparisons:  {len(test_scenarios):,}")
    print(f"CSV files saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--goals-per-map", type=int, default=5)
    parser.add_argument("--samples-per-goal", type=int, default=200)
    parser.add_argument("--test-scenarios-per-map", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    generate(parse_args())
