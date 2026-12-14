"""Bounded row sampling without floating-point index rounding."""
import torch


def uniform_row_indices(num_rows, max_rows, *, device="cpu"):
    if num_rows < 0 or max_rows <= 0:
        raise ValueError("Row count must be nonnegative and sample limit positive")
    count = min(num_rows, max_rows)
    ranks = torch.arange(count, dtype=torch.int64, device=device)
    if count <= 1:
        return ranks
    # Float32 linspace can round N-1 up to N beyond 2**24. Keep all
    # arithmetic integral, including the endpoints, for large Gaussian clouds.
    return torch.div(ranks * (num_rows - 1), count - 1, rounding_mode="floor")
