"""Fine-tune DenseDepth or score a saved checkpoint on the labeled test set."""

from depth_bench.densedepth import DenseDepth
from depth_bench.losses import densedepth_loss
from depth_bench.training import run


if __name__ == "__main__":
    run("densedepth", DenseDepth, loss_fn=densedepth_loss, supports_random_init=True)
