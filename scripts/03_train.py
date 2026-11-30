"""Step 3: fine-tune the glossing model with QLoRA. Needs the GPU machine.

Loss is computed only on the assistant's answer (the gloss lines), never on
the prompt. The adapter is saved to outputs/adapter.

    python scripts/03_train.py
    python scripts/03_train.py --epochs 2 --batch-size 2 --grad-accum 8
    python scripts/03_train.py --limit 200 --epochs 1      # quick smoke test

Reduced-time run (about 1.7 h on this card, 2000 examples, one epoch):

    python scripts/03_train.py --limit 2000 --epochs 1 --dev-limit 200 \
        --output outputs/adapter_fast

If the metrics are nearly flat but you want more, continue on fresh examples
without paying for the first stage again:

    python scripts/03_train.py --offset 2000 --limit 2000 --epochs 1 \
        --resume-from outputs/adapter_fast --lr 1e-4 --dev-limit 200 \
        --output outputs/adapter_fast
"""
import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.modeling import load_tokenizer, quantization_config  # noqa: E402
from gloss.paths import ADAPTER_DIR, DEFAULT_MODEL, DEV, OUTPUTS, TRAIN  # noqa: E402
from gloss.utils import read_jsonl, write_json  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(example, tokenizer, max_length):
    """Tokenise one chat example and mask the prompt out of the loss."""
    messages = example["messages"]
    from gloss.modeling import apply_chat_template
    prompt = apply_chat_template(tokenizer, messages[:-1], tokenize=False, add_generation_prompt=True)
    full = apply_chat_template(tokenizer, messages, tokenize=False)
    if not full.startswith(prompt):
        full = prompt + messages[-1]["content"] + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_length:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_length, limit=None, offset=0):
        rows = read_jsonl(path)
        if offset:
            rows = rows[offset:]
        if limit:
            rows = rows[:limit]
        encoded = [encode(r, tokenizer, max_length) for r in rows]
        self.items = [e for e in encoded if e is not None]
        self.dropped = len(encoded) - len(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class Collator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        width = max(len(b["input_ids"]) for b in batch)
        pad = lambda values, fill: values + [fill] * (width - len(values))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_token_id) for b in batch]),
            "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", default=str(ADAPTER_DIR))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-4bit", action="store_true", help="load the base model in bf16 instead of 4-bit")
    parser.add_argument("--limit", type=int, default=None, help="use only N training examples (after --offset); the file is already shuffled")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N training examples, for staged runs")
    parser.add_argument("--resume-from", default=None, help="continue training from an existing PEFT adapter directory")
    parser.add_argument("--dev-limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = "right"
    train = EncodedDataset(TRAIN, tokenizer, args.max_length, args.limit, args.offset)
    dev = EncodedDataset(DEV, tokenizer, args.max_length, args.dev_limit)
    print(f"train examples: {len(train)} (offset {args.offset}, dropped as too long: {train.dropped}); dev: {len(dev)}")

    kwargs = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if not args.no_4bit:
        kwargs["quantization_config"] = quantization_config()
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.config.use_cache = False
    if args.no_4bit:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.resume_from:
        model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
        print(f"resumed adapter from {args.resume_from}")
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
        ))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(OUTPUTS / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0,
            max_grad_norm=1.0,
            bf16=True,
            gradient_checkpointing=True,
            # group_by_length=True,  # not supported in this transformers version
            logging_steps=20,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            label_names=["labels"],
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train,
        eval_dataset=dev,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    write_json(Path(args.output) / "training_run.json", {
        "args": vars(args), "train_examples": len(train), "dropped_too_long": train.dropped,
        "log_history": trainer.state.log_history,
    })
    print(f"adapter saved to {args.output}")


if __name__ == "__main__":
    main()
