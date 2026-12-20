"""Seeded random streams, one per source of randomness.

Every random draw in the simulator comes from a generator built by `rng_for`.
Its seed is the root seed plus a spawn key that names the stream and the
position of the draw (scenario, replicate, developer, trajectory, ...). So:

- any developer, trajectory or example can be regenerated on its own, and the
  result does not depend on the order in which things are generated;
- the sources of randomness stay separate: changing a policy never changes
  the simulated data, and changing a nuisance transform never changes a
  prediction.
"""

import zlib

import numpy as np

# Streams (the first element of every spawn key).
DATA = 0  # the developer process: events, sites, trajectory lengths
CODE = 1  # generated code text: base files and edit-unit lines
MODEL = 2  # prediction policies
TRANSFORM = 3  # nuisance and capture transforms
BOOT = 4  # bootstrap resampling

# Purposes inside the MODEL stream. Each purpose has its own generator, so a
# policy that uses one purpose never shifts the draws of another. Different
# policies and dose levels therefore share their uniforms (common random numbers).
NEXT, FUTURE, WRONG_SITE, CORRUPT, HALLUCINATE_COUNT, HALLUCINATE_SITE = 0, 1, 2, 3, 4, 5
HALLUCINATE_TEXT, WRONG_SITE_SITE, ABSTAIN, INVALID = 6, 7, 8, 9


def name_code(name: str) -> int:
    """A stable integer for a name, for use in a spawn key (CRC-32, not Python's hash)."""
    return zlib.crc32(name.encode("utf-8"))


def rng_for(root_seed: int, stream: int, *keys: int) -> np.random.Generator:
    """Returns the generator for one stream at one position.

    Args:
        root_seed: The run's root seed.
        stream: One of DATA, CODE, MODEL, TRANSFORM, BOOT.
        *keys: Non-negative integers naming the position, e.g.
            (scenario code, replicate, developer, trajectory).
    """
    assert all(int(k) >= 0 for k in keys), f"spawn keys must be non-negative: {keys}"
    sequence = np.random.SeedSequence(root_seed, spawn_key=(stream, *map(int, keys)))
    return np.random.default_rng(sequence)
