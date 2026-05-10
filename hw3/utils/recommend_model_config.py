import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import (
    PAD_TOKEN,
    build_model,
    build_sequences,
    build_vocab,
    filter_poems,
)


def discover_json_files(data_dir):
    return sorted(path for path in Path(data_dir).glob("*.json"))


def load_poetry_records(file_paths):
    records = []
    skipped_files = []
    for file_path in file_paths:
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            skipped_files.append(file_path)
            continue

        if not isinstance(data, list):
            skipped_files.append(file_path)
            continue

        valid_items = [
            item
            for item in data
            if isinstance(item, dict) and isinstance(item.get("paragraphs"), list)
        ]
        if not valid_items:
            skipped_files.append(file_path)
            continue

        records.extend(valid_items)
    return records, skipped_files


def count_model_parameters(model):
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total_params, trainable_params


def summarize_dataset(sequences):
    num_sequences = len(sequences)
    total_tokens = sum(len(seq) for seq in sequences)
    avg_seq_len = total_tokens / max(num_sequences, 1)
    max_seq_len = max((len(seq) for seq in sequences), default=0)
    return {
        "num_sequences": num_sequences,
        "total_tokens": total_tokens,
        "avg_seq_len": avg_seq_len,
        "max_seq_len": max_seq_len,
    }


def recommend_model_config(stats, vocab_size):
    total_tokens = stats["total_tokens"]

    if total_tokens < 100_000:
        lstm_cfg = {"embed_dim": 64, "hidden_dim": 128, "num_layers": 1, "dropout": 0.3}
        transformer_cfg = {"embed_dim": 64, "num_heads": 2, "num_layers": 1, "ff_dim": 128, "dropout": 0.3}
        level = "small"
    elif total_tokens < 500_000:
        lstm_cfg = {"embed_dim": 96, "hidden_dim": 192, "num_layers": 1, "dropout": 0.25}
        transformer_cfg = {"embed_dim": 96, "num_heads": 4, "num_layers": 2, "ff_dim": 256, "dropout": 0.2}
        level = "medium"
    else:
        lstm_cfg = {"embed_dim": 128, "hidden_dim": 256, "num_layers": 2, "dropout": 0.2}
        transformer_cfg = {"embed_dim": 128, "num_heads": 4, "num_layers": 2, "ff_dim": 512, "dropout": 0.1}
        level = "large"

    approx_safe_params = max(total_tokens * 5, vocab_size * 64)
    return {
        "level": level,
        "approx_safe_params": approx_safe_params,
        "lstm": lstm_cfg,
        "transformer": transformer_cfg,
    }


def print_dataset_summary(stats, vocab_size, train_size, test_size):
    print("数据统计:")
    print(f"  词表大小: {vocab_size}")
    print(f"  总样本数: {stats['num_sequences']}")
    print(f"  训练样本数: {train_size}")
    print(f"  测试样本数: {test_size}")
    print(f"  总 token 数: {stats['total_tokens']}")
    print(f"  平均序列长度: {stats['avg_seq_len']:.2f}")
    print(f"  最长序列长度: {stats['max_seq_len']}")


def print_model_summary(model_name, model, recommendation):
    total_params, trainable_params = count_model_parameters(model)
    print(f"{model_name} 当前配置参数量:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  推荐配置: {recommendation}")


def build_args_namespace(base_args, model_name, vocab_size, max_seq_len, pad_id, recommendation):
    args = argparse.Namespace(
        model=model_name,
        embed_dim=recommendation["embed_dim"],
        hidden_dim=recommendation.get("hidden_dim", base_args.hidden_dim),
        ff_dim=recommendation.get("ff_dim", base_args.ff_dim),
        num_layers=recommendation["num_layers"],
        num_heads=recommendation.get("num_heads", base_args.num_heads),
        dropout=recommendation["dropout"],
        max_seq_len=max_seq_len,
    )
    return build_model(args, vocab_size, pad_id)


def parse_args():
    parser = argparse.ArgumentParser(description="Recommend model config based on poetry dataset size.")
    parser.add_argument("--data-dir", type=str, default="data/simple/poet")
    parser.add_argument("--allowed-line-lengths", type=str, default="5,7")
    parser.add_argument("--allowed-forms", type=str, default="4,8")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    allowed_lengths = {int(x) for x in args.allowed_line_lengths.split(",") if x.strip()}
    allowed_forms = {int(x) for x in args.allowed_forms.split(",") if x.strip()}

    data_dir = Path(args.data_dir)
    file_paths = discover_json_files(data_dir)
    print("读取数据文件:")
    for file_path in file_paths:
        print(file_path)

    data, skipped_files = load_poetry_records(file_paths)
    if skipped_files:
        print(f"跳过 {len(skipped_files)} 个非标准诗词 JSON 文件")
        for file_path in skipped_files[:10]:
            print(f"  跳过: {file_path}")

    chars, stoi, _ = build_vocab(data)
    vocab_size = len(chars)

    filtered_poems, skipped_count = filter_poems(data, allowed_lengths, allowed_forms)
    sequences = build_sequences(filtered_poems, stoi)
    if not sequences:
        raise ValueError("过滤后没有可用样本，请检查数据目录或过滤条件。")

    split_idx = int(len(sequences) * 0.8)
    train_sequences = sequences[:split_idx]
    test_sequences = sequences[split_idx:]
    pad_id = stoi[PAD_TOKEN]
    max_seq_len = max(len(seq) for seq in sequences)
    stats = summarize_dataset(sequences)
    recommendation = recommend_model_config(stats, vocab_size)

    print(f"过滤后保留诗词数: {len(filtered_poems)}")
    print(f"过滤掉的诗词数: {skipped_count}")
    print_dataset_summary(stats, vocab_size, len(train_sequences), len(test_sequences))
    print("经验建议:")
    print(f"  数据规模分级: {recommendation['level']}")
    print(f"  建议控制在约 {recommendation['approx_safe_params']:,} 参数以内更稳")

    lstm_model = build_args_namespace(args, "lstm", vocab_size, max_seq_len, pad_id, recommendation["lstm"])
    transformer_model = build_args_namespace(args, "transformer", vocab_size, max_seq_len, pad_id, recommendation["transformer"])
    print_model_summary("LSTM", lstm_model, recommendation["lstm"])
    print_model_summary("Transformer", transformer_model, recommendation["transformer"])


if __name__ == "__main__":
    main()
