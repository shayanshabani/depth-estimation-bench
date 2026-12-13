"""Train conditional depth diffusion or evaluate with DDIM sampling."""

from depth_bench.diffusion import DIFFUSION_STEPS, DiffusionDepth
from depth_bench.training import run


if __name__ == "__main__":
    run("diffusion", DiffusionDepth, diffusion_steps=DIFFUSION_STEPS)
