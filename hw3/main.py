import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
LEN5_TOKEN = "<LEN5>"
LEN7_TOKEN = "<LEN7>"
JUEJU_TOKEN = "<JUEJU>"
LUSHI_TOKEN = "<LUSHI>"
SPECIAL_TOKENS = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    LEN5_TOKEN,
    LEN7_TOKEN,
    JUEJU_TOKEN,
    LUSHI_TOKEN,
]

PUNCTUATION = "，。！？；、"


def list_files(path: Path):
    file_list = sorted(path.glob("*.json"))
    print("读取数据文件:")
    for item in file_list:
        print(item)
    return file_list


def load_data(file_paths: list[Path]):
    data = []
    for file_path in file_paths:
        data.extend(json.loads(file_path.read_text(encoding="utf-8")))
    return data


def normalize_line(line):
    return "".join(ch for ch in line if ch not in PUNCTUATION and not ch.isspace())


def split_clauses(line):
    clauses = []
    current = []
    for ch in line:
        if ch in PUNCTUATION:
            clause = "".join(current).strip()
            if clause:
                clauses.append(clause)
            current = []
        elif not ch.isspace():
            current.append(ch)
    clause = "".join(current).strip()
    if clause:
        clauses.append(clause)
    return clauses


def infer_poem_attributes(paragraphs):
    line_infos = []
    for line in paragraphs:
        clauses = split_clauses(line)
        if not clauses:
            continue
        clause_lengths = [len(clause) for clause in clauses]
        if len(set(clause_lengths)) != 1:
            return None
        half_line_length = clause_lengths[0]
        if half_line_length not in {5, 7}:
            return None
        line_infos.append(
            {
                "text": line.strip(),
                "clauses": clauses,
                "half_line_length": half_line_length,
                "full_line_length": sum(clause_lengths),
            }
        )

    if not line_infos:
        return None

    line_lengths = [info["half_line_length"] for info in line_infos]
    if len(set(line_lengths)) != 1:
        return None

    line_length = line_lengths[0]
    length_token = LEN5_TOKEN if line_length == 5 else LEN7_TOKEN

    line_count = len(line_infos)
    if line_count == 4:
        form_token = JUEJU_TOKEN
    elif line_count == 8:
        form_token = LUSHI_TOKEN
    else:
        return None

    return {
        "clean_lines": [normalize_line(info["text"]) for info in line_infos],
        "line_length": line_length,
        "line_count": line_count,
        "length_token": length_token,
        "form_token": form_token,
    }


def build_vocab(data: list):
    chars = set()
    for poet in data:
        for sentence in poet["paragraphs"]:
            chars.update(sentence)
    chars = SPECIAL_TOKENS + sorted(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode_tokens(tokens, stoi):
    unk_id = stoi[UNK_TOKEN]
    return [stoi.get(token, unk_id) for token in tokens]


def decode_ids(ids, itos):
    special_tokens = set(SPECIAL_TOKENS)
    return "".join(itos[idx] for idx in ids if itos[idx] not in special_tokens)


def filter_poems(data, allowed_lengths, allowed_forms):
    filtered = []
    skipped = 0
    for poet in data:
        attrs = infer_poem_attributes(poet["paragraphs"])
        if attrs is None:
            skipped += 1
            continue
        if attrs["line_length"] not in allowed_lengths:
            skipped += 1
            continue
        if attrs["line_count"] not in allowed_forms:
            skipped += 1
            continue
        filtered.append((poet, attrs))
    return filtered, skipped


def build_sequences(filtered_poems, stoi):
    sequences = []
    for poet, attrs in filtered_poems:
        text = "".join(poet["paragraphs"]).strip()
        if not text:
            continue
        tokens = [BOS_TOKEN, attrs["form_token"], attrs["length_token"], *list(text), EOS_TOKEN]
        ids = encode_tokens(tokens, stoi)
        sequences.append(ids)
    return sequences


class PoetryDataset(Dataset):
    def __init__(self, sequences, pad_id):
        self.samples = []
        self.pad_id = pad_id
        for ids in sequences:
            if len(ids) < 2:
                continue
            self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chunk = self.samples[idx]
        x = chunk[:-1]
        y = chunk[1:]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def collate_batch(batch, pad_id):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)

    padded_x = []
    padded_y = []
    for x, y in zip(xs, ys):
        pad_len = max_len - x.size(0)
        padded_x.append(torch.cat([x, torch.full((pad_len,), pad_id, dtype=torch.long)]))
        padded_y.append(torch.cat([y, torch.full((pad_len,), pad_id, dtype=torch.long)]))

    return torch.stack(padded_x), torch.stack(padded_y)


class LSTMPoetryModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, pad_id, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.residual_proj = nn.Linear(embed_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        residual = self.residual_proj(x)
        output, _ = self.lstm(x)
        output = self.dropout(output)
        output = output + residual
        logits = self.fc(output)
        return logits


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerPoetryModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, ff_dim, pad_id, dropout, max_len):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(embed_dim, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        seq_len = x.size(1)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        key_padding_mask = x.eq(self.pad_id)
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        output = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        logits = self.fc(output)
        return logits


def build_model(args, vocab_size, pad_id):
    if args.model == "lstm":
        return LSTMPoetryModel(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            pad_id=pad_id,
            dropout=args.dropout,
        )

    return TransformerPoetryModel(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ff_dim=args.ff_dim,
        pad_id=pad_id,
        dropout=args.dropout,
        max_len=args.max_seq_len,
    )


def evaluate(model, dataloader, criterion, device, vocab_size):
    model.eval()
    total_loss = 0.0
    total_steps = 0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item()
            total_steps += 1
    return total_loss / max(total_steps, 1)


def plot_loss_curves(train_losses, test_losses, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="train loss")
    plt.plot(epochs, test_losses, marker="s", label="test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def train(model, train_loader, test_loader, args, vocab_size, device):
    criterion = nn.CrossEntropyLoss(ignore_index=args.pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_training_steps = args.epochs * max(len(train_loader), 1)
    warmup_steps = int(total_training_steps * args.warmup_ratio)

    def lr_lambda(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = (current_step - warmup_steps) / float(max(1, total_training_steps - warmup_steps))
        return max(args.min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    train_losses = []
    test_losses = []
    best_test_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        model.train()
        total_loss = 0.0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            global_step += 1

            if args.log_interval > 0 and batch_idx % args.log_interval == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch:02d} | batch {batch_idx:04d}/{len(train_loader):04d} "
                    f"| loss: {loss.item():.4f} | lr: {current_lr:.6e}"
                )

        train_loss = total_loss / max(len(train_loader), 1)
        test_loss = evaluate(model, test_loader, criterion, device, vocab_size)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start_time
        print(
            f"Epoch {epoch:02d} | train loss: {train_loss:.4f} | test loss: {test_loss:.4f} "
            f"| lr: {current_lr:.6e} | time: {epoch_time:.1f}s"
        )

        if test_loss < best_test_loss - args.min_delta:
            best_test_loss = test_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), args.checkpoint_path)
            print(f"保存最佳模型到: {Path(args.checkpoint_path).resolve()}")
        else:
            patience_counter += 1
            print(f"验证集 loss 未提升，early stop 计数: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch:02d}. Best epoch: {best_epoch:02d}, best test loss: {best_test_loss:.4f}")
                break

    print(f"训练结束，最佳 epoch: {best_epoch:02d}，最佳 test loss: {best_test_loss:.4f}")
    return train_losses, test_losses, best_epoch, best_test_loss


def generate(model, prompt, stoi, itos, args, device, max_new_tokens=60):
    model.eval()
    prompt_tokens = [BOS_TOKEN, args.form_token, args.length_token, *list(prompt)]
    ids = encode_tokens(prompt_tokens, stoi)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(x)
        next_token_logits = logits[:, -1, :]
        temperature = max(args.temperature, 1e-5)
        next_token_logits = next_token_logits / temperature
        if args.top_k > 0:
            top_k = min(args.top_k, next_token_logits.size(-1))
            topk_values, _ = torch.topk(next_token_logits, top_k, dim=-1)
            min_topk = topk_values[:, -1].unsqueeze(-1)
            next_token_logits = next_token_logits.masked_fill(next_token_logits < min_topk, float("-inf"))
        probs = torch.softmax(next_token_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
        if next_id.item() == stoi[EOS_TOKEN]:
            break

    return decode_ids(x[0].tolist(), itos)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a poetry generator with LSTM or Transformer.")
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--data-dir", type=str, default="data/simple/poet")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", type=str, default="春")
    parser.add_argument("--generate-len", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--loss-plot", type=str, default="loss_curve.png")
    parser.add_argument("--checkpoint-path", type=str, default="best_model.pt")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--allowed-line-lengths", type=str, default="5,7")
    parser.add_argument("--allowed-forms", type=str, default="4,8")
    parser.add_argument("--target-line-length", type=int, default=5)
    parser.add_argument("--target-form", type=int, default=4)
    parser.add_argument("--multitask", action="store_true", help="Use mixed task training instead of single target task training.")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.patience <= 0:
        raise ValueError("patience 必须大于 0")
    if args.min_delta < 0:
        raise ValueError("min_delta 不能小于 0")
    if args.temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    if args.top_k < 0:
        raise ValueError("top_k 不能小于 0")
    if not 0 <= args.warmup_ratio < 1:
        raise ValueError("warmup_ratio 必须在 [0, 1) 范围内")
    if not 0 < args.min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio 必须在 (0, 1] 范围内")
    if args.log_interval < 0:
        raise ValueError("log_interval 不能小于 0")
    allowed_lengths = {int(x) for x in args.allowed_line_lengths.split(",") if x.strip()}
    allowed_forms = {int(x) for x in args.allowed_forms.split(",") if x.strip()}
    if not allowed_lengths.issubset({5, 7}):
        raise ValueError("allowed_line_lengths 只能包含 5 和/或 7")
    if not allowed_forms.issubset({4, 8}):
        raise ValueError("allowed_forms 只能包含 4 和/或 8")
    if args.target_line_length not in {5, 7}:
        raise ValueError("target_line_length 只能是 5 或 7")
    if args.target_form not in {4, 8}:
        raise ValueError("target_form 只能是 4 或 8")
    if args.target_line_length not in allowed_lengths:
        raise ValueError("target_line_length 必须包含在 allowed_line_lengths 中")
    if args.target_form not in allowed_forms:
        raise ValueError("target_form 必须包含在 allowed_forms 中")
    args.length_token = LEN5_TOKEN if args.target_line_length == 5 else LEN7_TOKEN
    args.form_token = JUEJU_TOKEN if args.target_form == 4 else LUSHI_TOKEN
    if args.multitask:
        active_lengths = allowed_lengths
        active_forms = allowed_forms
    else:
        active_lengths = {args.target_line_length}
        active_forms = {args.target_form}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    data_dir = Path(args.data_dir)
    data_file_list = list_files(data_dir)
    data = load_data(data_file_list)
    print("诗词总数:", len(data))

    chars, stoi, itos = build_vocab(data)
    vocab_size = len(chars)
    print("词表大小:", vocab_size)
    print("词表示例:", chars[:20])

    filtered_poems, skipped_count = filter_poems(data, active_lengths, active_forms)
    print("过滤后保留诗词数:", len(filtered_poems))
    print("过滤掉的诗词数:", skipped_count)
    if args.multitask:
        print(f"训练模式: 混合任务 | line_lengths={sorted(active_lengths)} | forms={sorted(active_forms)}")
    else:
        print(f"训练模式: 单任务 | {args.target_line_length}言 {args.target_form}句")
    sequences = build_sequences(filtered_poems, stoi)
    random.shuffle(sequences)

    split_idx = int(len(sequences) * 0.8)
    train_sequences = sequences[:split_idx]
    test_sequences = sequences[split_idx:]
    if not train_sequences or not test_sequences:
        raise ValueError("过滤后的数据不足以划分训练集和测试集，请检查数据目录或过滤条件。")

    pad_id = stoi[PAD_TOKEN]
    args.pad_id = pad_id
    args.max_seq_len = max(len(seq) for seq in sequences)

    train_dataset = PoetryDataset(train_sequences, pad_id)
    test_dataset = PoetryDataset(test_sequences, pad_id)
    print("训练样本数:", len(train_dataset))
    print("测试样本数:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )
    print("训练 batch 数:", len(train_loader))
    print("测试 batch 数:", len(test_loader))

    model = build_model(args, vocab_size, pad_id).to(device)
    print(model)

    train_losses, test_losses, best_epoch, best_test_loss = train(model, train_loader, test_loader, args, vocab_size, device)
    plot_loss_curves(train_losses, test_losses, args.loss_plot)
    print("loss 曲线已保存到:", Path(args.loss_plot).resolve())
    if Path(args.checkpoint_path).exists():
        model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
        model.to(device)
        print(f"已加载最佳模型: epoch {best_epoch:02d}, test loss {best_test_loss:.4f}")
    else:
        print("未找到最佳模型文件，将使用当前模型进行生成。")

    sample = generate(
        model=model,
        prompt=args.prompt,
        stoi=stoi,
        itos=itos,
        args=args,
        device=device,
        max_new_tokens=args.generate_len,
    )
    print("生成结果:")
    print(sample)


if __name__ == "__main__":
    main()
