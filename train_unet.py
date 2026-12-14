"""Train the small U-Net or score a saved checkpoint on the labeled test set."""

from depth_bench.training import evaluate as evaluate
from depth_bench.training import run
from depth_bench.unet import SmallUNet


def main():
    run("unet", lambda _, attention_gates: SmallUNet(attention_gates=attention_gates))


if __name__ == "__main__":
    main()
