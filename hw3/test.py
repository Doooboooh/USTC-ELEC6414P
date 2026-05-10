import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from main import (
    JUEJU_TOKEN,
    LEN5_TOKEN,
    LEN7_TOKEN,
    LUSHI_TOKEN,
    PAD_TOKEN,
    build_model,
    build_sequences,
    build_vocab,
    filter_poems,
    generate,
    list_files,
    load_data,
)


MODEL_CONFIGS = {
    "lstm_small": {
        "model": "lstm",
        "checkpoint_patterns": [
            "checkpoints/lstm_small_{task_tag}_best.pt",
            "checkpoints/lstm_small_best.pt",
        ],
        "embed_dim": 128,
        "hidden_dim": 256,
        "num_layers": 2,
        "num_heads": 4,
        "ff_dim": 512,
        "dropout": 0.3,
    },
    "lstm_medium": {
        "model": "lstm",
        "checkpoint_patterns": [
            "checkpoints/lstm_medium_{task_tag}_best.pt",
            "checkpoints/lstm_medium_best.pt",
        ],
        "embed_dim": 256,
        "hidden_dim": 512,
        "num_layers": 2,
        "num_heads": 4,
        "ff_dim": 512,
        "dropout": 0.25,
    },
    "lstm_large": {
        "model": "lstm",
        "checkpoint_patterns": [
            "checkpoints/lstm_large_{task_tag}_best.pt",
            "checkpoints/lstm_large_best.pt",
        ],
        "embed_dim": 256,
        "hidden_dim": 768,
        "num_layers": 3,
        "num_heads": 4,
        "ff_dim": 512,
        "dropout": 0.2,
    },
    "transformer_small": {
        "model": "transformer",
        "checkpoint_patterns": [
            "checkpoints/transformer_small_{task_tag}_best.pt",
            "checkpoints/transformer_small_best.pt",
        ],
        "embed_dim": 128,
        "hidden_dim": 256,
        "num_layers": 2,
        "num_heads": 4,
        "ff_dim": 512,
        "dropout": 0.2,
    },
    "transformer_medium": {
        "model": "transformer",
        "checkpoint_patterns": [
            "checkpoints/transformer_medium_{task_tag}_best.pt",
            "checkpoints/transformer_medium_best.pt",
        ],
        "embed_dim": 256,
        "hidden_dim": 256,
        "num_layers": 4,
        "num_heads": 8,
        "ff_dim": 1024,
        "dropout": 0.2,
    },
    "transformer_large": {
        "model": "transformer",
        "checkpoint_patterns": [
            "checkpoints/transformer_large_{task_tag}_best.pt",
            "checkpoints/transformer_large_best.pt",
        ],
        "embed_dim": 512,
        "hidden_dim": 256,
        "num_layers": 6,
        "num_heads": 8,
        "ff_dim": 2048,
        "dropout": 0.1,
    },
}


def make_task_tag(line_length, form):
    return f"{line_length}yan_{form}ju"


def resolve_checkpoint_path(config, line_length, form):
    task_tag = make_task_tag(line_length, form)
    for pattern in config["checkpoint_patterns"]:
        candidate = Path(pattern.format(task_tag=task_tag))
        if candidate.exists():
            return candidate
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Load trained poetry models and generate samples.")
    parser.add_argument("--data-dir", type=str, default="data/simple/poet")
    parser.add_argument("--prompt", type=str, default="明月")
    parser.add_argument("--generate-len", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--allowed-line-lengths", type=str, default="5,7")
    parser.add_argument("--allowed-forms", type=str, default="4,8")
    parser.add_argument("--target-line-length", type=int, default=5)
    parser.add_argument("--target-form", type=int, default=4)
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(MODEL_CONFIGS.keys()),
        help="Which model configs to test. Default: all known configs.",
    )
    return parser.parse_args()


def build_runtime_args(config, vocab_size, pad_id, max_seq_len, cli_args):
    runtime_args = SimpleNamespace()
    runtime_args.model = config["model"]
    runtime_args.embed_dim = config["embed_dim"]
    runtime_args.hidden_dim = config["hidden_dim"]
    runtime_args.num_layers = config["num_layers"]
    runtime_args.num_heads = config["num_heads"]
    runtime_args.ff_dim = config["ff_dim"]
    runtime_args.dropout = config["dropout"]
    runtime_args.pad_id = pad_id
    runtime_args.max_seq_len = max_seq_len
    runtime_args.generate_len = cli_args.generate_len
    runtime_args.temperature = cli_args.temperature
    runtime_args.top_k = cli_args.top_k
    runtime_args.target_line_length = cli_args.target_line_length
    runtime_args.target_form = cli_args.target_form
    runtime_args.length_token = LEN5_TOKEN if cli_args.target_line_length == 5 else LEN7_TOKEN
    runtime_args.form_token = JUEJU_TOKEN if cli_args.target_form == 4 else LUSHI_TOKEN
    return runtime_args


def main():
    args = parse_args()
    allowed_lengths = {int(x) for x in args.allowed_line_lengths.split(",") if x.strip()}
    allowed_forms = {int(x) for x in args.allowed_forms.split(",") if x.strip()}
    if args.target_line_length not in {5, 7} or args.target_form not in {4, 8}:
        raise ValueError("test.py 现在需要明确指定 target-line-length 为 5/7，target-form 为 4/8")
    target_pairs = [(args.target_line_length, args.target_form)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    data = load_data(list_files(Path(args.data_dir)))
    chars, stoi, itos = build_vocab(data)
    filtered_poems, skipped_count = filter_poems(data, allowed_lengths, allowed_forms)
    sequences = build_sequences(filtered_poems, stoi)
    if not sequences:
        raise ValueError("没有可用的诗词样本，请检查数据目录或过滤条件。")

    vocab_size = len(chars)
    pad_id = stoi[PAD_TOKEN]
    max_seq_len = max(len(seq) for seq in sequences)

    print("词表大小:", vocab_size)
    print("过滤后保留诗词数:", len(filtered_poems))
    print("过滤掉的诗词数:", skipped_count)
    print(f"生成设定: prompt={args.prompt} | targets={target_pairs}")
    print()

    for model_name in args.models:
        if model_name not in MODEL_CONFIGS:
            print(f"[跳过] 未知模型配置: {model_name}")
            continue

        config = MODEL_CONFIGS[model_name]
        print(f"===== {model_name} =====")
        for line_length, form in target_pairs:
            checkpoint_path = resolve_checkpoint_path(config, line_length, form)
            if checkpoint_path is None:
                print(f"[{line_length}言/{form}句]")
                print(f"[跳过] 未找到可用 checkpoint，尝试过: {config['checkpoint_patterns']}")
                continue

            pair_args = SimpleNamespace(
                generate_len=args.generate_len,
                temperature=args.temperature,
                top_k=args.top_k,
                target_line_length=line_length,
                target_form=form,
            )
            runtime_args = build_runtime_args(config, vocab_size, pad_id, max_seq_len, pair_args)
            model = build_model(runtime_args, vocab_size, pad_id).to(device)
            state_dict = torch.load(checkpoint_path, map_location=device)
            strict = True
            if config["model"] == "transformer" and "pos_encoding.pe" in state_dict:
                if state_dict["pos_encoding.pe"].shape != model.state_dict()["pos_encoding.pe"].shape:
                    del state_dict["pos_encoding.pe"]
                    strict = False
            model.load_state_dict(state_dict, strict=strict)
            model.eval()
            sample = generate(
                model=model,
                prompt=args.prompt,
                stoi=stoi,
                itos=itos,
                args=runtime_args,
                device=device,
                max_new_tokens=args.generate_len,
            )
            print(f"[{line_length}言/{form}句]")
            print(f"checkpoint: {checkpoint_path}")
            print(sample)
        print()


if __name__ == "__main__":
    main()
