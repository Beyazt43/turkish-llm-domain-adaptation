import argparse
import json
import tomllib
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.baseline import write_report
from turkish_qa.data import Example, build_messages, load_examples
from turkish_qa.model import load_quantized_model


def load_training_split(directory: Path) -> tuple[list[Example], dict]:
    # Read only the training rows. The manifest ties them to the reviewed split.
    data = (directory / "train.jsonl").read_bytes()
    manifest = (directory / "manifest.json").read_bytes()
    try:
        expected_hash = json.loads(manifest)["splits"]["train"]["sha256"]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing training checksum in the split manifest.") from error
    digest = sha256(data).hexdigest()
    if digest != expected_hash:
        raise ValueError("Training data does not match the split manifest.")
    return load_examples(data), {
        "train_sha256": digest,
        "manifest_sha256": sha256(manifest).hexdigest(),
    }


def tokenize_example(
    tokenizer, example: Example, system_prompt: str, max_tokens: int
) -> dict[str, list[int]]:
    # Start from the inference prefix so training learns at the same reply boundary.
    messages = build_messages(example.context, example.question, system_prompt)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    answer = tokenizer.encode(example.answer, add_special_tokens=False)
    if not answer or tokenizer.eos_token_id is None:
        raise ValueError(
            f"Expected answer tokens and an end-of-turn token for {example.id}"
        )
    completion = answer + [tokenizer.eos_token_id]
    input_ids = prompt + completion
    if len(input_ids) > max_tokens:
        raise ValueError(
            f"{example.id} exceeds {max_tokens} tokens including the answer."
        )

    # The prompt stays visible to attention. Only the answer and stop token get labels.
    return {
        "input_ids": input_ids,
        "completion_mask": [0] * len(prompt) + [1] * len(completion),
    }


def train(
    baseline: dict,
    config: dict,
    examples: list[Example],
    provenance: dict,
    output_dir: Path,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    if output_dir.exists():
        raise FileExistsError(f"Checkpoint directory already exists: {output_dir}")
    if config["max_steps"] < 1:
        raise ValueError("The smoke test requires a positive max_steps.")

    set_seed(config["seed"])
    tokenizer, base, quantization = load_quantized_model(baseline["model"])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        tokenize_example(
            tokenizer, example, baseline["system_prompt"], config["max_sequence_tokens"]
        )
        for example in examples
    ]

    # Recompute activations during backward to lower VRAM use. PEFT also freezes the base.
    checkpointing = {"use_reentrant": False}
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs=checkpointing,
    )
    lora = config["lora"]
    # Train low-rank updates on attention and MLP projections while base weights stay frozen.
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            bias="none",
            revision=baseline["model"]["revision"],
        ),
    )
    trainable = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA weights to be trainable.")
    before = {name: param.detach().cpu().clone() for name, param in trainable.items()}

    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=Dataset.from_list(rows),
            args=SFTConfig(
                output_dir=str(Path(temporary) / "trainer"),
                seed=config["seed"],
                max_steps=config["max_steps"],
                per_device_train_batch_size=config["micro_batch_size"],
                gradient_accumulation_steps=config["gradient_accumulation_steps"],
                learning_rate=config["learning_rate"],
                lr_scheduler_type="constant",
                optim="adamw_torch",
                bf16=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs=checkpointing,
                max_length=config["max_sequence_tokens"],
                completion_only_loss=True,
                dataset_kwargs={"skip_prepare_dataset": True},
                logging_steps=1,
                logging_nan_inf_filter=False,
                report_to=[],
                save_strategy="no",
                disable_tqdm=True,
            ),
        )
        # The TRL collator converts masked prompt positions and padding to -100.
        # Inspect a batch through the real data loader before starting the optimizer.
        masks = {tuple(row["input_ids"]): row["completion_mask"] for row in rows}
        batch = next(iter(trainer.get_train_dataloader()))
        for input_ids, labels, attention in zip(
            batch["input_ids"].tolist(),
            batch["labels"].tolist(),
            batch["attention_mask"].tolist(),
            strict=True,
        ):
            attended = sum(attention)
            tokens = input_ids[:attended]
            mask = masks[tuple(tokens)]
            expected = [
                token if supervised else -100
                for token, supervised in zip(tokens, mask, strict=True)
            ] + [-100] * (len(input_ids) - attended)
            if (
                attention != [1] * attended + [0] * (len(input_ids) - attended)
                or labels != expected
                or expected[0] != -100
                or expected[attended - 1] != tokenizer.eos_token_id
            ):
                raise RuntimeError(
                    "Expected a masked prompt, answer labels, and stop token."
                )

        result = trainer.train()  # backpropagation computes their gradients, then the optimizer uses those gradients to update their values.
        steps = [row for row in trainer.state.log_history if "loss" in row]
        if (
            result.global_step != config["max_steps"]
            or len(steps) != result.global_step
            or not isfinite(result.training_loss)
            or any(
                not isfinite(row["loss"]) or not isfinite(row["grad_norm"])
                for row in steps
            )
        ):
            raise RuntimeError(
                "Training did not finish with finite loss and gradient norms."
            )
        changed = sum(
            not torch.equal(before[name], param.detach().cpu())
            for name, param in trainable.items()
        )
        if changed == 0 or any(
            not torch.isfinite(param).all().item() for param in trainable.values()
        ):
            raise RuntimeError(
                "Expected finite adapter weights that changed during training."
            )

        # Publish only the adapter and its run report after all smoke checks pass.
        pending = Path(temporary) / "adapter"
        model.save_pretrained(pending, safe_serialization=True)
        write_report(
            pending / "training.json",
            {
                "config": config,
                "base_model": baseline["model"],
                "system_prompt": baseline["system_prompt"],
                "quantization": quantization.to_dict(),
                "dataset": {**provenance, "train_examples": len(rows)},
                "steps": steps,
                "summary": {
                    "optimizer_steps": result.global_step,
                    "train_loss": result.training_loss,
                    "trainable_parameters": sum(
                        param.numel() for param in trainable.values()
                    ),
                    "changed_adapter_tensors": changed,
                    "adapter_tensors": len(trainable),
                    "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(0),
                    "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(0),
                },
                "environment": {
                    "gpu": torch.cuda.get_device_name(0),
                    "cuda_runtime": torch.version.cuda,
                    "packages": {
                        name: version(name)
                        for name in (
                            "torch",
                            "transformers",
                            "bitsandbytes",
                            "peft",
                            "trl",
                            "datasets",
                            "accelerate",
                        )
                    },
                },
            },
        )
        pending.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a small QLoRA training smoke test."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_smoke.toml"))
    parser.add_argument(
        "--baseline-config", type=Path, default=Path("configs/baseline.toml")
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/processed/expanded")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("checkpoints/qlora-smoke")
    )
    parser.add_argument("--seed", type=int, help="Override the configured training seed.")
    args = parser.parse_args()

    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    baseline = tomllib.loads(args.baseline_config.read_text(encoding="utf-8"))
    examples, provenance = load_training_split(args.data_dir)
    print(f"Training on the {len(examples)}-example training split.", flush=True)
    train(baseline, config, examples, provenance, args.output_dir)
    print(f"Saved adapter and training report to {args.output_dir}.")


if __name__ == "__main__":
    main()
