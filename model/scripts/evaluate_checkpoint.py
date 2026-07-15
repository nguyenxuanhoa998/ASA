"""
Danh gia mot checkpoint da luu (khong train them): load lai model + config tu best_model.pt,
chay full evaluation (5 metric, per-band, confusion matrix) tren val/test, ghi results.json.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import Wav2Vec2FeatureExtractor

from train_baseline_audio import (
    NUM_CLASSES,
    PROJECT_ROOT,
    ASAAudioModel,
    Config,
    build_loader,
    evaluate,
    load_splits,
    print_report,
    set_seed,
)


def main():
    parser = argparse.ArgumentParser(description="Danh gia mot checkpoint co san, khong train them")
    parser.add_argument("--checkpoint", type=str, required=True, help="Duong dan toi best_model.pt")
    parser.add_argument("--output_dir", type=str, default=None,
                         help="Thu muc ghi results.json (mac dinh = thu muc chua checkpoint)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    print(f"Nap checkpoint: {ckpt_path}", flush=True)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = Config(**checkpoint["config"])
    best_epoch = checkpoint["epoch"]
    print(f"Checkpoint tu epoch {best_epoch}", flush=True)
    print(f"Config: {asdict(config)}", flush=True)

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    class _NullLogger:
        def info(self, msg):
            print(msg, flush=True)

        def warning(self, msg):
            print(msg, flush=True)

    logger = _NullLogger()

    splits = load_splits(logger)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(config.model_name)

    val_loader = build_loader(splits["val"], config, train=False, feature_extractor=feature_extractor)
    test_loader = build_loader(splits["test"], config, train=False, feature_extractor=feature_extractor)

    model = ASAAudioModel(config, NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_result = evaluate(model, val_loader, device, config)
    test_result = evaluate(model, test_loader, device, config)

    print_report("VAL", val_result)
    print_report("TEST", test_result)

    output = {
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_val_qwk": val_result["overall"]["qwk"],
        "val_metrics": val_result["overall"],
        "val_per_band": val_result["per_band"],
        "val_confusion_matrix": val_result["confusion_matrix"],
        "test_metrics": test_result["overall"],
        "test_per_band": test_result["per_band"],
        "test_confusion_matrix": test_result["confusion_matrix"],
        "note": "Danh gia truc tiep tu checkpoint co san (khong train them, training bi dung giua chung do RAM crash o epoch 15).",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi ket qua vao {results_path}", flush=True)


if __name__ == "__main__":
    main()
