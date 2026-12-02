#!/usr/bin/env python3
"""QLoRA/LoRA fine-tuning pipeline for SOUNDMIND spectrogram VLM variants (Qwen3-VL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records and verify referenced spectrogram image paths exist."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item.get("messages") or []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        img_path = Path(part["image"])
                        if not img_path.is_file():
                            raise FileNotFoundError(
                                f"{path}:{idx}: missing spectrogram image {img_path}"
                            )
        records.append(item)
    if not records:
        raise ValueError(f"Dataset file {path} is empty")
    return records


def _extract_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image":
                    images.append(Image.open(part["image"]).convert("RGB"))
    return images


def _format_messages_for_processor(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize image paths into PIL images for Hugging Face multimodal chat templates."""
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if part.get("type") == "image":
                    new_parts.append({"type": "image"})
                else:
                    new_parts.append(part)
            formatted.append({"role": msg["role"], "content": new_parts})
        else:
            formatted.append(msg)
    return formatted


def run_training(
    config_path: Path,
    train_jsonl: Path,
    val_jsonl: Path | None,
    dry_run: bool = False,
    merge_adapter: bool = True,
    max_steps: int = -1,
) -> dict[str, Any]:
    """Validate config/data and run QLoRA training (or exit after validation on --dry-run)."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    train_records = load_jsonl(train_jsonl)
    val_records = load_jsonl(val_jsonl) if val_jsonl and val_jsonl.is_file() else []

    summary = {
        "tag": cfg["tag"],
        "base_model": cfg["base_model"],
        "license": cfg["license"],
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "output_dir": cfg["output_dir"],
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Run training on a GPU machine or pass --dry-run to validate."
        )

    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = bool(major_cc >= 8 and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(cfg["base_model"])
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    bnb_config = None
    if cfg.get("use_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForImageTextToText.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    if cfg.get("use_4bit", True):
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    max_len = int(cfg.get("max_seq_len", 2048))

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts: list[str] = []
        prompt_lens: list[int] = []
        images_batch: list[list[Image.Image]] = []

        for sample in batch:
            msgs = sample["messages"]
            imgs = _extract_images(msgs)
            norm_msgs = _format_messages_for_processor(msgs)
            full_text = processor.apply_chat_template(
                norm_msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_text = processor.apply_chat_template(
                norm_msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            texts.append(full_text)
            images_batch.append(imgs)
            prompt_ids = processor(
                text=[prompt_text],
                images=[imgs] if imgs else None,
                return_tensors="pt",
            )["input_ids"]
            prompt_lens.append(prompt_ids.shape[1])

        inputs = processor(
            text=texts,
            images=images_batch if any(images_batch) else None,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        labels = inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for row_idx, p_len in enumerate(prompt_lens):
            labels[row_idx, :p_len] = -100
        labels[labels == pad_id] = -100
        inputs["labels"] = labels
        return inputs

    out_dir = Path(cfg["output_dir"])
    adapter_dir = out_dir / "adapter"
    args = TrainingArguments(
        output_dir=str(out_dir / "runs"),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        num_train_epochs=float(cfg.get("num_train_epochs", 3)),
        max_steps=max_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if val_records else "no",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_records,
        eval_dataset=val_records or None,
        data_collator=collate_fn,
    )
    trainer.train()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    if merge_adapter:
        del model
        torch.cuda.empty_cache()
        base = AutoModelForImageTextToText.from_pretrained(
            cfg["base_model"],
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        merged_dir = out_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        summary["merged_dir"] = str(merged_dir)

    summary["adapter_dir"] = str(adapter_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a SOUNDMIND spectrogram VLM variant.")
    parser.add_argument("--config", type=Path, required=True, help="Path to training/configs/<tag>.json")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset only")
    parser.add_argument("--no-merge", action="store_true", help="Skip merging LoRA adapter into safetensors")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max training steps override")
    args = parser.parse_args(argv)

    summary = run_training(
        config_path=args.config,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        dry_run=args.dry_run,
        merge_adapter=not args.no_merge,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
