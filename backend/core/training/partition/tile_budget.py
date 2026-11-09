"""Aligned fine-tile layouts chosen by a hard token budget."""

from functools import lru_cache
from math import ceil

from .core import PartitionBox, PartitionPlan, PartitionRegion, _draw_u01


def _balanced(total, count):
    return [(index + 1) * total // count - index * total // count for index in range(count)]


def _row_heights(height, columns, limits, count):
    heights = [min(limit, max(1, height * cols // count))
               for cols, limit in zip(columns, limits)]
    for _ in range(height - sum(heights)):
        row = max((index for index, limit in enumerate(limits) if heights[index] < limit),
                  key=lambda index: height * columns[index] - count * heights[index])
        heights[row] += 1
    return heights


def _shift(sizes, limits, quantile, ratio_span):
    sizes = sizes.copy()
    for index in range(len(sizes) - 1):
        a, b = sizes[index:index + 2]
        margin = int((a + b) * ratio_span + 1e-9)
        low = max(1 - a, b - limits[index + 1], -margin)
        high = min(b - 1, limits[index] - a, margin)
        shift = low + round((high - low) * quantile)
        sizes[index] += shift
        sizes[index + 1] -= shift
    return sizes


def _boxes(heights, widths, transpose):
    boxes = []
    top = 0
    for height, row in zip(heights, widths):
        left = 0
        for width in row:
            y0, x0, y1, x1 = 2 * top, 2 * left, 2 * (top + height), 2 * (left + width)
            boxes.append(PartitionBox(x0, y0, x1, y1) if transpose else PartitionBox(y0, x0, y1, x1))
            left += width
        top += height
    return tuple(boxes)


def _layout_score(boxes):
    return (max(max(box.height, box.width) / min(box.height, box.width) for box in boxes),
            max(box.tokens for box in boxes))


def _two_tile_limits(sizes, limits, ratio_span):
    if len(sizes) != 2:
        return limits
    # Keep reflected cuts in the configured ratio range, rounded to the parent grid.
    upper = ceil(sum(sizes) * (0.5 + ratio_span) - 1e-9)
    return [min(limit, upper) for limit in limits]


@lru_cache(maxsize=1024)
def tile_candidates(height, width, budget, max_regions, ratio_min, ratio_max):
    """Enumerate a finite set for the smallest fitting band or rectangular grid."""
    if min(height, width) < 2 or height % 2 or width % 2:
        raise ValueError(f"Adaptive Anima grid {width}x{height} must align to 2x2 tokens")
    if budget < 4:
        return ()
    cell_budget = budget // 4
    area = (height // 2) * (width // 2)
    first_count = max(2, (area + cell_budget - 1) // cell_budget)
    for count in range(first_count, max_regions + 1):
        layouts = []
        for transpose in (False, True):
            h, w = (width // 2, height // 2) if transpose else (height // 2, width // 2)
            for rows in range(1, min(h, count) + 1):
                columns = _balanced(count, rows)
                if max(columns) > w:
                    continue
                widths = [_balanced(w, cols) for cols in columns]
                limits = [cell_budget // max(row) for row in widths]
                if min(limits) < 1 or sum(limits) < h:
                    continue
                heights = _row_heights(h, columns, limits, count)
                layouts.append((_layout_score(_boxes(heights, widths, transpose)),
                                heights, widths, limits, transpose))
        if not layouts:
            continue
        best_score = min(layout[0] for layout in layouts)
        ratio_span = min(0.5 - ratio_min, ratio_max - 0.5) if count == 2 else 0.15
        variants = {}
        for score, heights, widths, limits, transpose in layouts:
            if score != best_score:
                continue
            if count == 2:
                limits = _two_tile_limits(heights, limits, ratio_span)
            for quantile in (None, 0.25, 0.75):
                shifted = heights if quantile is None else _shift(heights, limits, quantile, ratio_span)
                adjusted = widths
                if quantile is not None:
                    adjusted = []
                    for row, row_height in zip(widths, shifted):
                        column_limits = [cell_budget // row_height] * len(row)
                        if count == 2:
                            column_limits = _two_tile_limits(row, column_limits, ratio_span)
                        adjusted.append(_shift(row, column_limits, quantile, ratio_span))
                boxes = _boxes(shifted, adjusted, transpose)
                for flip_y, flip_x in ((False, False), (False, True), (True, False), (True, True)):
                    reflected = (PartitionBox(
                        height - box.bottom if flip_y else box.top,
                        width - box.right if flip_x else box.left,
                        height - box.top if flip_y else box.bottom,
                        width - box.left if flip_x else box.right,
                    ) for box in boxes)
                    key = tuple(sorted(reflected, key=lambda box: (box.top, box.left)))
                    if key not in variants:
                        variants[key] = PartitionPlan(height, width,
                            tuple(PartitionRegion(box, box) for box in key), f"tile_budget:{budget}")
        return tuple(variants.values())
    return ()


def select_tile_plan(options, seed, epoch, batch_position):
    scale = max(weight for weight, _ in options)
    weights = [weight / scale for weight, _ in options]
    remaining = _draw_u01(seed, epoch, batch_position, "tile_budget") * sum(weights)
    plans = options[-1][1]
    for weight, (_, candidates) in zip(weights, options):
        remaining -= weight
        if remaining < 0:
            plans = candidates
            break
    fraction = _draw_u01(seed, epoch, batch_position, "tile_boundary")
    return plans[min(len(plans) - 1, int(fraction * len(plans)))]
