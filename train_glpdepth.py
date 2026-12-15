"""Fine-tune GLPDepth or score a saved checkpoint on the labeled test set."""

from depth_bench.glpdepth import GLPDepth
from depth_bench.losses import silog_loss
from depth_bench.training import run


if __name__ == "__main__":
    run("glpdepth", GLPDepth, loss_fn=silog_loss, supports_random_init=True)
