import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import PAD_TOKEN, build_model, build_sequences, build_vocab, filter_poems
from utils.recommend_model_config import discover_json_files, load_poetry_records


MODEL_PRESETS = {
    "lstm_small": {"model": "lstm", "embed_dim": 128, "hidden_dim": 256, "num_layers": 2, "num_heads": 4, "ff_dim": 512, "dropout": 0.3},
    "lstm_medium": {"model": "lstm", "embed_dim": 256, "hidden_dim": 512, "num_layers": 2, "num_heads": 4, "ff_dim": 512, "dropout": 0.25},
    "lstm_large": {"model": "lstm", "embed_dim": 256, "hidden_dim": 768, "num_layers": 3, "num_heads": 4, "ff_dim": 512, "dropout": 0.2},
    "transformer_small": {"model": "transformer", "embed_dim": 128, "hidden_dim": 256, "num_layers": 2, "num_heads": 4, "ff_dim": 512, "dropout": 0.2},
    "transformer_medium": {"model": "transformer", "embed_dim": 256, "hidden_dim": 256, "num_layers": 4, "num_heads": 8, "ff_dim": 1024, "dropout": 0.2},
    "transformer_large": {"model": "transformer", "embed_dim": 512, "hidden_dim": 256, "num_layers": 6, "num_heads": 8, "ff_dim": 2048, "dropout": 0.1},
}


def count_model_parameters(model):
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total_params, trainable_params


def parse_args():
    parser = argparse.ArgumentParser(description="Print model architecture and parameter counts.")
    parser.add_argument("--data-dir", type=str, default="data/simple/poet")
    parser.add_argument("--allowed-line-lengths", type=str, default="5,7")
    parser.add_argument("--allowed-forms", type=str, default="4,8")
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(MODEL_PRESETS.keys()),
        help="Model presets to print. Default: all known presets.",
    )
    return parser.parse_args()


def build_runtime_args(config, pad_id, max_seq_len):
    return SimpleNamespace(
        model=config["model"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        ff_dim=config["ff_dim"],
        dropout=config["dropout"],
        pad_id=pad_id,
        max_seq_len=max_seq_len,
    )


def main():
    args = parse_args()
    allowed_lengths = {int(x) for x in args.allowed_line_lengths.split(",") if x.strip()}
    allowed_forms = {int(x) for x in args.allowed_forms.split(",") if x.strip()}

    data_dir = Path(args.data_dir)
    data, skipped_files = load_poetry_records(discover_json_files(data_dir))
    if skipped_files:
        print(f"Skipped {len(skipped_files)} non-standard JSON files.")

    chars, stoi, _ = build_vocab(data)
    filtered_poems, skipped_count = filter_poems(data, allowed_lengths, allowed_forms)
    sequences = build_sequences(filtered_poems, stoi)
    if not sequences:
        raise ValueError("No usable sequences found. Check data directory or filters.")

    vocab_size = len(chars)
    pad_id = stoi[PAD_TOKEN]
    max_seq_len = max(len(seq) for seq in sequences)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Filtered poems: {len(filtered_poems)}")
    print(f"Skipped poems: {skipped_count}")
    print(f"Max sequence length: {max_seq_len}")
    print()

    for model_name in args.models:
        if model_name not in MODEL_PRESETS:
            print(f"[skip] Unknown model preset: {model_name}")
            continue

        config = MODEL_PRESETS[model_name]
        runtime_args = build_runtime_args(config, pad_id, max_seq_len)
        model = build_model(runtime_args, vocab_size, pad_id)
        total_params, trainable_params = count_model_parameters(model)

        print(f"===== {model_name} =====")
        print(model)
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print()


if __name__ == "__main__":
    main()
