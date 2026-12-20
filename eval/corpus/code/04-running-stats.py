"""Running statistics over a stream of numbers, without storing the stream.

Mean and variance use Welford's update, which stays accurate for long streams where the naive
"sum of squares minus square of sum" loses digits. The median is estimated from a fixed-size
reservoir sample.
"""

import math
import random
from typing import Iterable, Optional


class RunningStats:
    def __init__(self, reservoir_size: int = 1024, seed: int = 0) -> None:
        if reservoir_size < 1:
            raise ValueError("reservoir_size must be positive")
        self.count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.minimum: Optional[float] = None
        self.maximum: Optional[float] = None
        self._reservoir: list[float] = []
        self._reservoir_size = reservoir_size
        self._rng = random.Random(seed)

    def add(self, value: float) -> None:
        if math.isnan(value):
            raise ValueError("NaN is not a valid observation")
        self.count += 1
        delta = value - self._mean
        self._mean += delta / self.count
        self._m2 += delta * (value - self._mean)

        if self.minimum is None or value < self.minimum:
            self.minimum = value
        if self.maximum is None or value > self.maximum:
            self.maximum = value

        # Reservoir sampling: every observation ends up in the sample with equal probability.
        if len(self._reservoir) < self._reservoir_size:
            self._reservoir.append(value)
        else:
            slot = self._rng.randrange(self.count)
            if slot < self._reservoir_size:
                self._reservoir[slot] = value

    def extend(self, values: Iterable[float]) -> None:
        for value in values:
            self.add(value)

    @property
    def mean(self) -> float:
        if self.count == 0:
            raise ValueError("no observations")
        return self._mean

    @property
    def variance(self) -> float:
        """Sample variance (divides by n - 1)."""
        if self.count < 2:
            raise ValueError("variance needs at least two observations")
        return self._m2 / (self.count - 1)

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)

    def standard_error(self) -> float:
        return self.stddev / math.sqrt(self.count)

    def median_estimate(self) -> float:
        if not self._reservoir:
            raise ValueError("no observations")
        ordered = sorted(self._reservoir)
        middle = len(ordered) // 2
        if len(ordered) % 2 == 1:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    def summary(self) -> str:
        return (
            f"n={self.count} mean={self.mean:.4f} sd={self.stddev:.4f} "
            f"min={self.minimum:.4f} max={self.maximum:.4f} median~{self.median_estimate():.4f}"
        )


def test_matches_direct_computation() -> None:
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    stats = RunningStats()
    stats.extend(values)
    assert stats.count == 8
    assert abs(stats.mean - 5.0) < 1e-12
    # Sum of squared deviations is 32, so the sample variance is 32 / 7.
    assert abs(stats.variance - 32.0 / 7.0) < 1e-12
    assert stats.minimum == 2.0 and stats.maximum == 9.0
    assert stats.median_estimate() == 4.5


def test_is_stable_with_a_large_offset() -> None:
    stats = RunningStats()
    stats.extend(1e9 + x for x in (4.0, 7.0, 13.0, 16.0))
    assert abs(stats.variance - 30.0) < 1e-6


if __name__ == "__main__":
    test_matches_direct_computation()
    test_is_stable_with_a_large_offset()
    demo = RunningStats(reservoir_size=64, seed=42)
    demo.extend(math.sin(i / 10.0) * 3.0 + 10.0 for i in range(10_000))
    print(demo.summary())
