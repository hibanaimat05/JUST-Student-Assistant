"""Phase 3 reconstructed training entry point."""
import argparse
import json
import time
from pathlib import Path

import yaml
import torch
from datasets import Dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--four-bit", action="store_true")
    parser.add_argument("--unsloth", action="store_true")
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--grad-accum", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.unsloth:
        from unsloth import FastLanguageModel

    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        BitsAndBytesConfig, Trainer, TrainingArguments,
        set_seed
    )
    from peft import (
        LoraConfig, get_peft_model,
        prepare_model_for_kbit_training
    )

    root = Path(__file__).resolve().parent
    cfg = yaml.safe_load(
        (root / "config.yaml").read_text()
    )["phase3"]

    set_seed(cfg["seed"])
    a = cfg["adapter"]
    t = cfg["training"]

    if args.unsloth:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["model"],
            max_seq_length=args.max_length,
            dtype=torch.float16,
            load_in_4bit=True
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=a["rank"],
            lora_alpha=a["alpha"],
            lora_dropout=a["dropout"],
            target_modules=a["target_modules"],
            bias="none",
            random_state=cfg["seed"],
            use_gradient_checkpointing="unsloth"
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
        kwargs = {"dtype": torch.float16}

        if args.four_bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            kwargs["device_map"] = {"": 0}

        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"], **kwargs
        )

        if args.four_bit:
            model = prepare_model_for_kbit_training(model)

        model = get_peft_model(model, LoraConfig(
            r=a["rank"],
            lora_alpha=a["alpha"],
            lora_dropout=a["dropout"],
            target_modules=a["target_modules"],
            bias="none",
            task_type="CAUSAL_LM"
        ))

    model.config.use_cache = False
    model.print_trainable_parameters()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = [
        json.loads(line)
        for line in (root / cfg["data"]).read_text().splitlines()
        if line.strip()
    ]

    messages = [
        {"messages": [
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": r["answer"]}
        ]}
        for r in records
    ]

    split = Dataset.from_list(messages).train_test_split(
        test_size=cfg["validation_fraction"],
        seed=cfg["seed"]
    )

    def encode(row):
        msg = row["messages"]

        prompt = tokenizer.apply_chat_template(
            msg[:1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        full = (
            prompt + msg[1]["content"] +
            "<|im_end|>" + chr(10)
        )

        prefix = tokenizer(
            prompt, add_special_tokens=False
        )["input_ids"]

        ids = tokenizer(
            full, add_special_tokens=False
        )["input_ids"]

        if ids[:len(prefix)] != prefix:
            raise ValueError("Prompt token alignment failed")

        ids = ids[:args.max_length]
        labels = ids.copy()

        labels[:min(len(prefix), len(ids))] = (
            [-100] * min(len(prefix), len(ids))
        )

        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": labels
        }

    train = split["train"].map(
        encode, remove_columns=["messages"]
    )
    val = split["test"].map(
        encode, remove_columns=["messages"]
    )

    for ds in (train, val):
        if any(all(x == -100 for x in r["labels"]) for r in ds):
            raise ValueError("Increase max-length: answer truncated")

    def collate(rows):
        n = max(len(r["input_ids"]) for r in rows)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}

        for r in rows:
            pad = n - len(r["input_ids"])
            batch["input_ids"].append(
                r["input_ids"] + [tokenizer.pad_token_id] * pad
            )
            batch["attention_mask"].append(
                r["attention_mask"] + [0] * pad
            )
            batch["labels"].append(
                r["labels"] + [-100] * pad
            )

        return {k: torch.tensor(v) for k, v in batch.items()}

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=t["epochs"],
        max_steps=t["optimizer_steps"],
        learning_rate=t["learning_rate"],
        warmup_steps=t["warmup_steps"],
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=t["logging_steps"],
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_strategy="steps",
        save_steps=t["eval_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        seed=cfg["seed"],
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        data_collator=collate
    )

    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)

    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start

    peak = [
        torch.cuda.max_memory_allocated(i) / 1024**3
        for i in range(torch.cuda.device_count())
    ]

    out = Path(args.output)
    adapter = out / "adapter"

    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))

    metrics = {
        "training_time_seconds": elapsed,
        "peak_gpu_memory_gib": peak,
        "optimizer_steps": trainer.state.global_step,
        "best_validation_loss": trainer.state.best_metric,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        ),
        "adapter_size_mib": sum(
            f.stat().st_size for f in adapter.rglob("*")
            if f.is_file()
        ) / 1024**2
    }

    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    (out / "training_log.json").write_text(
        json.dumps(trainer.state.log_history, indent=2)
    )

if __name__ == "__main__":
    main()
