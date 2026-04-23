"""
train.py
========
CLI script để train các model ASL Sign Language Recognition.

Sử dụng:
    # Train Simple CNN trên small dataset (no augmentation)
    python scripts/train.py --model simple_cnn

    # Train Baseline CNN trên small dataset (no augmentation)
    python scripts/train.py --model baseline_cnn

    # Train Baseline CNN + augmentation
    python scripts/train.py --model baseline_aug

    # Train Complete Model (dual-input)
    python scripts/train.py --model complete_model
"""

import argparse
import sys
from pathlib import Path

# Thêm project root vào sys.path để import src.*
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import torch

from src.utils.seed import set_seed
from src.utils.logger import setup_logger
from src.data.dataset import build_datasets
from src.data.dataloader import build_dataloaders
from src.engine.loss import build_loss
from src.engine.trainer import Trainer
from src.engine.evaluator import Evaluator


# ── Model registry ────────────────────────────────────────────────────────────


def build_model(model_name: str, cfg_model: dict):
    """Factory tạo model từ tên + config."""
    if model_name == "simple_cnn":
        from src.models.simple_cnn import SimpleCNN

        return SimpleCNN(
            num_classes=cfg_model.get("num_classes", 24),
        )

    elif model_name in ("baseline_cnn", "baseline_aug"):
        from src.models.baseline_cnn import BaselineCNN

        hp = cfg_model.get("hyperparameters", {})
        return BaselineCNN(
            num_classes=cfg_model.get("num_classes", 24),
            dropout_prob=hp.get("dropout_prob", 0.2),
        )

    elif model_name == "complete_model":
        from src.models.complete_model import CompleteModel

        hp = cfg_model.get("hyperparameters", {})
        return CompleteModel(
            num_classes=cfg_model.get("num_classes", 24),
            dropout_prob=hp.get("dropout_prob", 0.2),
        )

    else:
        raise ValueError(f"Model '{model_name}' không được hỗ trợ.")


def build_optimizer(model, cfg_training: dict) -> torch.optim.Optimizer:
    """Factory tạo optimizer từ config."""
    opt_cfg = cfg_training.get("optimizer", {})
    lr = opt_cfg.get("lr", 0.0005)
    weight_decay = opt_cfg.get("weight_decay", 0.0)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train ASL Sign Language Model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["simple_cnn", "baseline_cnn", "baseline_aug", "complete_model"],
        help="Tên model cần train.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["small", "large"],
        help="Dataset (override data.yaml). Default: lấy từ data.yaml.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Số epochs (override config). Default: lấy từ config.",
    )
    args = parser.parse_args()

    # ── Load configs ──────────────────────────────────────────────────────
    cfg_dir = PROJECT_ROOT / "configs"

    with open(cfg_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with open(cfg_dir / "data.yaml", "r", encoding="utf-8") as f:
        cfg_data = yaml.safe_load(f)

    # Load model-specific config
    if args.model in ("simple_cnn", "baseline_cnn", "baseline_aug"):
        with open(cfg_dir / "model" / "baseline.yaml", "r", encoding="utf-8") as f:
            all_model_cfgs = yaml.safe_load(f)
        cfg_model = all_model_cfgs[args.model]
    else:
        with open(cfg_dir / "model" / "complete.yaml", "r", encoding="utf-8") as f:
            all_model_cfgs = yaml.safe_load(f)
        cfg_model = all_model_cfgs["complete_model"]

    # ── Override từ CLI args ──────────────────────────────────────────────
    if args.dataset:
        cfg_data["active_dataset"] = args.dataset

    cfg_training = cfg_model.get("training", cfg.get("training", {}))
    if args.epochs:
        cfg_training["epochs"] = args.epochs

    # ── Setup ─────────────────────────────────────────────────────────────
    seed = cfg["project"].get("seed", 42)
    set_seed(seed)

    device = torch.device(
        cfg["project"].get("device", "cuda") if torch.cuda.is_available() else "cpu"
    )

    log_dir = cfg["paths"].get("logs_dir", "experiments/logs")
    logger = setup_logger(name=args.model, log_dir=log_dir)

    logger.info(f"Model: {args.model}")
    logger.info(f"Dataset: {cfg_data['active_dataset']}")
    logger.info(f"Device: {device}")
    logger.info(f"Seed: {seed}")

    # ── Data ──────────────────────────────────────────────────────────────
    datasets = build_datasets(cfg_data, cfg_model)
    loaders = build_dataloaders(datasets, cfg_training)

    # ── Model, Loss, Optimizer ────────────────────────────────────────────
    active_ds = cfg_data["active_dataset"]
    cfg_model["num_classes"] = cfg_data[active_ds]["num_classes"]

    model = build_model(args.model, cfg_model)
    logger.info(f"\n{model}")

    criterion = build_loss(cfg.get("loss", {}))
    optimizer = build_optimizer(model, cfg_training)

    logger.info(f"Optimizer: Adam (lr={optimizer.defaults['lr']})")
    logger.info(f"Loss: {criterion}")

    # ── Train ─────────────────────────────────────────────────────────────
    checkpoint_dir = str(
        Path(cfg["paths"].get("checkpoints_dir", "experiments/checkpoints"))
        / args.model
    )

    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=cfg_training.get("epochs", 10),
        checkpoint_dir=checkpoint_dir,
        logger=logger,
    )

    history = trainer.fit()

    # ── Evaluate trên test set ────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Đánh giá trên TEST SET")
    logger.info("=" * 60)

    class_names = cfg_data[active_ds]["classes"]
    evaluator = Evaluator(
        model=model,
        dataloader=loaders["test"],
        device=device,
        class_names=class_names,
        logger=logger,
    )

    results = evaluator.evaluate()
    evaluator.print_report()


if __name__ == "__main__":
    main()
