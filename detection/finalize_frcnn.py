from __future__ import annotations

import argparse

from detection.train_frcnn import finalize_fasterrcnn_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover Faster R-CNN final test metrics from best checkpoint.")
    parser.add_argument("--epochs-completed", type=int, default=None)
    parser.add_argument("--training-time-sec", type=float, default=None)
    args = parser.parse_args()

    finalize_fasterrcnn_from_checkpoint(
        epochs_completed=args.epochs_completed,
        training_time_sec=args.training_time_sec,
    )


if __name__ == "__main__":
    main()
