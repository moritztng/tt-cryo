"""Column-wise work split over a Tensix core grid (avoids tt-metal work_split.cpp group-2 bug)."""
from __future__ import annotations

import ttnn


def core_count(grid) -> int:
    return int(grid.x) * int(grid.y)


def units_per_core(units: int, cores: int) -> tuple[int, int, int, int]:
    num_cores = min(units, cores)
    if num_cores <= 0:
        return 0, 0, 0, 0
    per, rem = divmod(units, num_cores)
    if rem == 0:
        return num_cores, num_cores, per, 0
    return num_cores, rem, per + 1, per


def column_ranges(start: int, count: int, height: int) -> list:
    out = []
    x, y = divmod(start, height)
    if count > 0 and y != 0:
        take = min(count, height - y)
        out.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y + take - 1)))
        count -= take
        x += 1
    if count > 0:
        full, count = divmod(count, height)
        if full:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x + full - 1, height - 1)))
            x += full
        if count:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x, count - 1)))
    return out


def split_work_to_cores(grid, units: int, max_cores: int = 0):
    height = int(grid.y)
    cores = core_count(grid)
    num_cores, n1, w1, w2 = units_per_core(units, min(max_cores, cores) if max_cores else cores)
    crs = ttnn.CoreRangeSet
    return (
        num_cores,
        crs(column_ranges(0, num_cores, height)),
        crs(column_ranges(0, n1, height)),
        crs(column_ranges(n1, num_cores - n1, height)),
        w1,
        w2,
    )
