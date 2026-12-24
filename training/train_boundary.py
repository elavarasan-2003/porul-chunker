"""Train a sliding-window token classifier for semantic boundary detection.

Designed for Google Colab T4 GPUs (``AutoModelForTokenClassification`` with FP16 AMP,
class-imbalance ``pos_weight``, validation F1 checkpointing, and threshold tuning).
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.windowing import (  # noqa: E402
    DEFAULT_LEFT_CONTEXT_UNITS,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_UNIT_TOKENS,
    DEFAULT_RIGHT_CONTEXT_UNITS,
    IGNORE_INDEX,
    PackedWindow,
    UnitSample,
    compute_boundary_metrics,
    find_best_threshold,
    load_grouped_jsonl,
    pack_document_windows,
    reconstruct_unit_probabilities,
)

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def compute_clamped_pos_weight(
    docs: Sequence[Sequence[UnitSample]],
    *,
    min_weight: float = 1.5,
    max_weight: float = 4.0,
) -> float:
    """Compute positive class weight from training docs (excluding unit index 0)."""
    positives = 0
    negatives = 0
    for units in docs:
        for unit in units[1:]:
            if unit.label == 1:
                positives += 1
            else:
                negatives += 1

    if positives == 0:
        return min_weight
    raw_weight = negatives / positives
    return max(min_weight, min(max_weight, raw_weight))


def _set_seed(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _pack_split(
    docs: Sequence[Sequence[UnitSample]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    left_context_units: int,
    right_context_units: int,
    max_unit_tokens: int,
) -> tuple[list[list[PackedWindow]], list[PackedWindow]]:
    """Pack every document in a split into sliding windows."""
    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102)
    unk_id = int(tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0)

    def _tokenize(text: str) -> list[int]:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]

    doc_windows: list[list[PackedWindow]] = []
    flat_windows: list[PackedWindow] = []
    for units in docs:
        packed = pack_document_windows(
            units,
            _tokenize,
            max_seq_len=max_seq_len,
            left_context_units=left_context_units,
            right_context_units=right_context_units,
            max_unit_tokens=max_unit_tokens,
            cls_token_id=cls_id,
            sep_token_id=sep_id,
            unk_token_id=unk_id,
        )
        doc_windows.append(packed)
        flat_windows.extend(packed)
    return doc_windows, flat_windows


def _collate_windows(
    batch: Sequence[PackedWindow],
    *,
    pad_token_id: int,
    torch_mod: Any,
) -> dict[str, Any]:
    """Dynamically pad a batch of ``PackedWindow`` items to max batch length."""
    max_len = max(len(item.input_ids) for item in batch)
    input_ids_batch: list[list[int]] = []
    attention_mask_batch: list[list[int]] = []
    labels_batch: list[list[int]] = []

    for item in batch:
        pad_len = max_len - len(item.input_ids)
        input_ids_batch.append([*item.input_ids, *([pad_token_id] * pad_len)])
        attention_mask_batch.append([*item.attention_mask, *([0] * pad_len)])
        labels_batch.append([*item.labels, *([IGNORE_INDEX] * pad_len)])

    return {
        "input_ids": torch_mod.tensor(input_ids_batch, dtype=torch_mod.long),
        "attention_mask": torch_mod.tensor(attention_mask_batch, dtype=torch_mod.long),
        "labels": torch_mod.tensor(labels_batch, dtype=torch_mod.long),
    }


def _predict_split_probabilities(
    model: Any,
    docs: Sequence[Sequence[UnitSample]],
    doc_windows: Sequence[Sequence[PackedWindow]],
    *,
    batch_size: int,
    pad_token_id: int,
    device: Any,
    use_fp16: bool,
    torch_mod: Any,
) -> tuple[list[int], list[float]]:
    """Run inference over packed document windows and return aligned unit probs."""
    model.eval()
    flat_windows: list[PackedWindow] = [w for dw in doc_windows for w in dw]
    flat_logits: list[list[list[float]]] = []

    with torch_mod.no_grad():
        for start in range(0, len(flat_windows), batch_size):
            batch_items = flat_windows[start : start + batch_size]
            batch = _collate_windows(batch_items, pad_token_id=pad_token_id, torch_mod=torch_mod)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch_mod.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits_cpu = outputs.logits.detach().float().cpu().tolist()
            for item, seq_logits in zip(batch_items, logits_cpu, strict=True):
                flat_logits.append(seq_logits[: len(item.input_ids)])

    y_true: list[int] = []
    y_probs: list[float] = []
    cursor = 0
    for units, packed in zip(docs, doc_windows, strict=True):
        count = len(packed)
        doc_logits = flat_logits[cursor : cursor + count]
        cursor += count

        doc_probs = reconstruct_unit_probabilities(len(units), packed, doc_logits)
        y_true.extend(0 if idx == 0 else unit.label for idx, unit in enumerate(units))
        y_probs.extend(doc_probs)

    return y_true, y_probs


def train_boundary_model(
    *,
    data_dir: Path,
    output_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 3e-5,
    seed: int = 42,
    fp16: bool | None = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    left_context_units: int = DEFAULT_LEFT_CONTEXT_UNITS,
    right_context_units: int = DEFAULT_RIGHT_CONTEXT_UNITS,
    max_unit_tokens: int = DEFAULT_MAX_UNIT_TOKENS,
) -> dict[str, Any]:
    """Train, validate, tune threshold, and test the boundary classification model."""
    torch_mod = importlib.import_module("torch")
    transformers_mod = importlib.import_module("transformers")

    _set_seed(seed, torch_mod)
    device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    use_fp16 = (
        bool(torch_mod.cuda.is_available())
        if fp16 is None
        else (fp16 and device.type == "cuda")
    )

    train_docs = load_grouped_jsonl(data_dir / "train.jsonl")
    val_docs = load_grouped_jsonl(data_dir / "val.jsonl")
    test_docs = load_grouped_jsonl(data_dir / "test.jsonl")

    pos_weight = compute_clamped_pos_weight(train_docs)
    print(f"Device: {device} | fp16={use_fp16} | pos_weight={pos_weight:.4f}")

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(model_name)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    _, train_windows = _pack_split(
        train_docs,
        tokenizer,
        max_seq_len=max_seq_len,
        left_context_units=left_context_units,
        right_context_units=right_context_units,
        max_unit_tokens=max_unit_tokens,
    )
    val_doc_windows, val_windows = _pack_split(
        val_docs,
        tokenizer,
        max_seq_len=max_seq_len,
        left_context_units=left_context_units,
        right_context_units=right_context_units,
        max_unit_tokens=max_unit_tokens,
    )
    test_doc_windows, test_windows = _pack_split(
        test_docs,
        tokenizer,
        max_seq_len=max_seq_len,
        left_context_units=left_context_units,
        right_context_units=right_context_units,
        max_unit_tokens=max_unit_tokens,
    )

    print(
        f"Windows -> train={len(train_windows)}, val={len(val_windows)}, test={len(test_windows)}"
    )

    model = transformers_mod.AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=2,
    ).to(device)

    class_weights = torch_mod.tensor([1.0, pos_weight], dtype=torch_mod.float32, device=device)
    loss_fn = torch_mod.nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)

    optimizer = torch_mod.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_windows) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = transformers_mod.get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch_mod.amp.GradScaler("cuda", enabled=use_fp16)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = output_dir / "best_model"
    best_val_f1 = -1.0
    epoch_history: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = list(train_windows)
        rng.shuffle(shuffled)
        total_loss = 0.0
        num_batches = 0

        for start in range(0, len(shuffled), batch_size):
            batch_items = shuffled[start : start + batch_size]
            batch = _collate_windows(batch_items, pad_token_id=pad_token_id, torch_mod=torch_mod)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch_mod.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits.view(-1, 2), labels.view(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch_mod.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.item())
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        val_true, val_probs = _predict_split_probabilities(
            model,
            val_docs,
            val_doc_windows,
            batch_size=batch_size,
            pad_token_id=pad_token_id,
            device=device,
            use_fp16=use_fp16,
            torch_mod=torch_mod,
        )
        val_metrics = compute_boundary_metrics(val_true, val_probs, threshold=0.5)
        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_precision": val_metrics.precision,
            "val_recall": val_metrics.recall,
            "val_f1": val_metrics.f1,
        }
        epoch_history.append(epoch_record)
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_P={val_metrics.precision:.4f} val_R={val_metrics.recall:.4f} "
            f"val_F1={val_metrics.f1:.4f}"
        )

        if val_metrics.f1 > best_val_f1:
            best_val_f1 = val_metrics.f1
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

    best_model = transformers_mod.AutoModelForTokenClassification.from_pretrained(
        best_model_dir
    ).to(device)

    val_true, val_probs = _predict_split_probabilities(
        best_model,
        val_docs,
        val_doc_windows,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
        device=device,
        use_fp16=use_fp16,
        torch_mod=torch_mod,
    )
    optimal_threshold, best_val_metrics = find_best_threshold(val_true, val_probs)

    test_true, test_probs = _predict_split_probabilities(
        best_model,
        test_docs,
        test_doc_windows,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
        device=device,
        use_fp16=use_fp16,
        torch_mod=torch_mod,
    )
    test_metrics = compute_boundary_metrics(test_true, test_probs, threshold=optimal_threshold)

    porul_config = {
        "model_name": model_name,
        "optimal_threshold": optimal_threshold,
        "max_seq_len": max_seq_len,
        "max_unit_tokens": max_unit_tokens,
        "left_context_units": left_context_units,
        "right_context_units": right_context_units,
        "cls_token_id": int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101),
        "sep_token_id": int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102),
        "pad_token_id": pad_token_id,
        "unk_token_id": int(tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0),
    }
    (output_dir / "porul_config.json").write_text(
        json.dumps(porul_config, indent=2),
        encoding="utf-8",
    )

    metrics_payload: dict[str, Any] = {
        "model_name": model_name,
        "optimal_threshold": optimal_threshold,
        "pos_weight": pos_weight,
        "dataset_counts": {
            "train_docs": len(train_docs),
            "train_units": sum(len(d) for d in train_docs),
            "train_windows": len(train_windows),
            "val_docs": len(val_docs),
            "val_units": sum(len(d) for d in val_docs),
            "val_windows": len(val_windows),
            "test_docs": len(test_docs),
            "test_units": sum(len(d) for d in test_docs),
            "test_windows": len(test_windows),
        },
        "val": best_val_metrics.to_dict(),
        "test": test_metrics.to_dict(),
        "epoch_history": epoch_history,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "fp16": use_fp16,
        },
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    print(
        f"Optimal threshold (val): {optimal_threshold:.2f} | val_F1={best_val_metrics.f1:.4f} | "
        f"test_P={test_metrics.precision:.4f} test_R={test_metrics.recall:.4f} "
        f"test_F1={test_metrics.f1:.4f}"
    )
    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``train_boundary.py``."""
    parser = argparse.ArgumentParser(
        description="Train PorulChunker sliding-window token classifier for boundary detection."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing train.jsonl, val.jsonl, and test.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/boundary_model"),
        help="Directory where best_model/, porul_config.json, and training_metrics.json are saved.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face backbone model name (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FP16 mixed precision (defaults to True when CUDA is available).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for boundary detector training."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    train_boundary_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        fp16=args.fp16,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
