from pathlib import Path


# Paths
project_dir = Path(__file__).resolve().parent

# Dataset
dataset_root = project_dir / "few_shot_classification-main" / "code"
train_dir = dataset_root / "train"
val_dir = dataset_root / "val"
test_dir = dataset_root / "test"

# Image preprocessing
image_size = 192
augmentation_mode = "light"
use_normalize = False
normalize_mean = (0.485, 0.456, 0.406)
normalize_std = (0.229, 0.224, 0.225)

# Training
learning_rate = 1e-3
weight_decay = 1e-4
num_epochs = 40
random_seed = 42
num_workers = 0
early_stopping_patience = 8
lr_scheduler_patience = 3
lr_scheduler_factor = 0.5
pretrained = True
pretrained_finetune_mode = "finetune"

# Experiments
model_names = [
    "custom_residual_cnn",
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
]
batch_sizes = {
    "custom_residual_cnn": 32,
    "resnet50": 16,
    "efficientnet_b0": 16,
    "convnext_tiny": 16,
}

# Final VKR candidate models. These are used by run_final_experiments.py.
final_model_names = [
    "improved_custom_residual_cnn",
    "efficientnet_b1",
]

final_model_configs = {
    "improved_custom_residual_cnn": {
        "image_size": 192,
        "batch_size": 32,
        "augmentation_mode": "medium",
        "use_normalize": False,
        "pretrained": False,
        "finetune_mode": "finetune",
        "label_smoothing": 0.05,
        "weight_decay": 1e-4,
        "stages": [
            {
                "name": "train",
                "epochs": 60,
                "learning_rate": 7e-4,
                "trainable_mode": "finetune",
                "scheduler": "cosine",
                "early_stopping_patience": 12,
            },
        ],
    },
    "efficientnet_b1": {
        "image_size": 224,
        "batch_size": 16,
        "augmentation_mode": "medium",
        "use_normalize": True,
        "pretrained": True,
        "finetune_mode": "freeze_backbone",
        "label_smoothing": 0.05,
        "weight_decay": 1e-4,
        "stages": [
            {
                "name": "head",
                "epochs": 5,
                "learning_rate": 1e-3,
                "trainable_mode": "freeze_backbone",
                "scheduler": "cosine",
                "early_stopping_patience": 5,
            },
            {
                "name": "finetune",
                "epochs": 40,
                "learning_rate": 1e-4,
                "trainable_mode": "finetune",
                "scheduler": "cosine",
                "early_stopping_patience": 10,
            },
        ],
    },
}

# Paths
artifacts_dir = project_dir / "artifacts"
comparison_csv_path = artifacts_dir / "comparison_results.csv"
comparison_json_path = artifacts_dir / "comparison_results.json"


def get_model_artifact_dir(model_name: str) -> Path:
    return artifacts_dir / model_name


def get_batch_size(model_name: str) -> int:
    return batch_sizes.get(model_name, 16)


def get_final_model_config(model_name: str) -> dict:
    if model_name not in final_model_configs:
        raise ValueError(f"Unknown final model config: {model_name}")
    return final_model_configs[model_name]


# Backward-compatible defaults for train.py, evaluate.py and infer.py.
default_model_name = "custom_residual_cnn"
batch_size = get_batch_size(default_model_name)
checkpoints_dir = get_model_artifact_dir(default_model_name) / "checkpoints"
plots_dir = get_model_artifact_dir(default_model_name) / "plots"
metrics_dir = get_model_artifact_dir(default_model_name) / "metrics"
class_mapping_path = metrics_dir / "class_mapping.json"
history_path = metrics_dir / "history.json"
best_model_path = checkpoints_dir / "best_model.pt"
confusion_matrix_path = plots_dir / "confusion_matrix_full_normalized.png"
history_plot_path = plots_dir / "training_history.png"
