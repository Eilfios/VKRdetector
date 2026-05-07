from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

import config
from dataset import get_eval_transform
from model import build_model
from utils import load_json


def load_model_for_inference(
    checkpoint_path: str | Path = config.best_model_path,
    mapping_path: str | Path = config.class_mapping_path,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[int, str], torch.device]:
    """Load trained model. This function is convenient for future PySide6 GUI code."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mapping = load_json(mapping_path)
    idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(
        num_classes=len(idx_to_class),
        model_name=checkpoint.get("model_name", config.default_model_name),
        pretrained=False,
        finetune_mode=checkpoint.get("finetune_mode", config.pretrained_finetune_mode),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, idx_to_class, device


@torch.no_grad()
def predict_image(
    image_path: str | Path,
    model: torch.nn.Module,
    idx_to_class: dict[int, str],
    device: torch.device,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    image = Image.open(image_path).convert("RGB")
    transform = get_eval_transform()
    tensor = transform(image).unsqueeze(0).to(device)

    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)
    top_probs, top_indices = torch.topk(probabilities, k=min(top_k, probabilities.size(1)), dim=1)

    results = []
    for prob, idx in zip(top_probs[0].cpu().tolist(), top_indices[0].cpu().tolist()):
        results.append((idx_to_class[idx], prob))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Pokemon character class for one image.")
    parser.add_argument("image_path", type=str, help="Path to image file")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions")
    parser.add_argument("--checkpoint", type=str, default=str(config.best_model_path))
    args = parser.parse_args()

    model, idx_to_class, device = load_model_for_inference(checkpoint_path=args.checkpoint)
    predictions = predict_image(
        args.image_path,
        model=model,
        idx_to_class=idx_to_class,
        device=device,
        top_k=args.top_k,
    )

    print(f"Image: {args.image_path}")
    print("Top predictions:")
    for rank, (class_name, probability) in enumerate(predictions, start=1):
        print(f"{rank}. {class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()
