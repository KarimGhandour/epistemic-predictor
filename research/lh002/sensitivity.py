"""Explore whether table degradation at eight sensors depends on growing prior mass."""

from measure import run

if __name__ == "__main__":
    for j, name in enumerate(["ind", "exact", "noisy", "star", "cluster"]):
        run(8, name, 0, 981320 + 2 * j, True)
