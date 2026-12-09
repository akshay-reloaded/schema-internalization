"""A hard ceiling on MLX's memory use, so training cannot swap the machine out.

MLX defaults its memory limit to 1.5x the GPU's *max recommended working set*
(here 1.5 x 17.2 GB = 24.5 GB on a 25.8 GB machine). That overcommit is
deliberate on MLX's part -- unified memory means an allocation past the
recommended set still succeeds -- but past ~17 GB macOS is paging the rest of
the system out to satisfy it, which is what freezes the UI. MLX never raises;
it just keeps allocating until the OS is thrashing.

`apply()` undoes the overcommit:

  memory limit  the ceiling MLX allocates against. Set to a fraction of
                physical RAM, so the OS keeps a working set of its own. Past
                it MLX reclaims from its cache first and only raises once RAM
                *and* swap are exhausted -- so this is a guideline, not a
                guarantee, and the real protection is the headroom it leaves.
  cache limit   MLX keeps freed buffers in a cache rather than returning them
                to the OS, and that cache defaults to the *memory* limit --
                i.e. it will hoard the whole machine. Capping it is what makes
                resident memory fall back between steps.
  wired limit   bytes MLX may keep non-pageable. Left at MLX's default of 0
                for training; mlx_lm's generate() raises it to the model size
                for the duration of a generation, which is fine and bounded.

Both limits are settable per-run:

  HARNESSFT_MEM_FRACTION   fraction of physical RAM MLX may use (default 0.75)
  HARNESSFT_MEM_LIMIT_GB   absolute ceiling in GB; overrides the fraction
  HARNESSFT_CACHE_LIMIT_GB buffer-cache ceiling in GB (default 2.0)
"""

from __future__ import annotations

import os

import mlx.core as mx

DEFAULT_MEM_FRACTION = 0.75
DEFAULT_CACHE_LIMIT_GB = 2.0

GB = 1 << 30


def _physical_memory() -> int:
    info = mx.device_info()
    return int(info.get("memory_size") or os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def apply(verbose: bool = True) -> tuple[int, int]:
    """Cap MLX memory and buffer cache. Returns the (memory, cache) limits in bytes."""
    total = _physical_memory()

    if (explicit := os.environ.get("HARNESSFT_MEM_LIMIT_GB")):
        mem_limit = int(float(explicit) * GB)
    else:
        fraction = float(os.environ.get("HARNESSFT_MEM_FRACTION", DEFAULT_MEM_FRACTION))
        mem_limit = int(fraction * total)

    cache_limit = int(float(os.environ.get("HARNESSFT_CACHE_LIMIT_GB", DEFAULT_CACHE_LIMIT_GB)) * GB)

    previous_mem = mx.set_memory_limit(mem_limit)
    # Order matters: set_memory_limit does not lower an already-larger cache
    # limit, so the cache must be capped afterwards or it stays at the default.
    mx.set_cache_limit(cache_limit)

    if verbose:
        print(
            f"[memcap] physical {total / GB:.1f} GB | "
            f"MLX memory limit {previous_mem / GB:.1f} -> {mem_limit / GB:.1f} GB | "
            f"cache limit {cache_limit / GB:.1f} GB | "
            f"headroom for macOS {(total - mem_limit) / GB:.1f} GB",
            flush=True,
        )
    return mem_limit, cache_limit


def report_peak(label: str = "run") -> None:
    print(
        f"[memcap] {label}: peak {mx.get_peak_memory() / GB:.2f} GB active, "
        f"{mx.get_active_memory() / GB:.2f} GB live, "
        f"{mx.get_cache_memory() / GB:.2f} GB cached",
        flush=True,
    )
