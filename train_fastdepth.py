"""Fine-tune FastDepth or score a saved checkpoint on the labeled test set."""

from depth_bench.fastdepth import FastDepth
from depth_bench.training import run


if __name__ == "__main__":
    run("fastdepth", FastDepth, supports_random_init=True)
