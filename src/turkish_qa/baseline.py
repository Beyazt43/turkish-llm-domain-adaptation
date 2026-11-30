import argparse
import json
import platform
import tomllib
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile
from time import perf_counter

from turkish_qa.data import Example, build_messages, load_examples
from turkish_qa.metrics import score_answer


def run_baseline(config: dict, examples: list[Example]) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and the CUDA PyTorch build.")
    device = torch.device("cuda:0")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The baseline requires a CUDA GPU with native BF16 support.")

    model_id = config["model"]["id"]
    revision = config["model"]["revision"]
    # Pin weights and tokenizer together so the vocabulary and chat template match.
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # NF4 shrinks weight storage. Matrix operations use BF16, and even the
    # quantization scales are compressed through double quantization.
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        use_safetensors=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    load_peak = torch.cuda.max_memory_allocated(device)

    predictions = []
    for index, example in enumerate(examples):
        messages = build_messages(example.context, example.question, config["system_prompt"])
        # Qwen's template translates message roles into tokens and marks the reply boundary.
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = inputs["input_ids"].shape[-1]
        # Reject oversized inputs before truncation could remove answer evidence.
        if input_tokens > config["max_input_tokens"]:
            raise ValueError(f"{example.id} exceeds the input token limit ({input_tokens} tokens)")

        # Give each row a stable seed so earlier generations cannot affect its sampling.
        seed = config["seed"] + index
        set_seed(seed)
        inputs = inputs.to(device)
        # CUDA runs asynchronously. Synchronize around generate to measure GPU completion.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        # Inference skips gradient bookkeeping because the baseline never updates weights.
        with torch.inference_mode():
            output = model.generate(**inputs, **config["generation"])
        torch.cuda.synchronize(device)
        latency_ms = (perf_counter() - start) * 1_000
        peak_bytes = torch.cuda.max_memory_allocated(device)

        # The causal model returns the input tokens followed by the generated answer.
        new_tokens = output[0, input_tokens:]
        prediction = tokenizer.decode(new_tokens.tolist(), skip_special_tokens=True).strip()
        exact_match, token_f1 = score_answer(prediction, example.answer)
        predictions.append(
            {
                "id": example.id,
                "source_id": example.source_id,
                "question": example.question,
                "reference": example.answer,
                "prediction": prediction,
                "exact_match": exact_match,
                "token_f1": token_f1,
                "input_tokens": input_tokens,
                "generated_tokens": len(new_tokens),
                "seed": seed,
                "latency_ms": latency_ms,
                "peak_vram_bytes": peak_bytes,
            }
        )
        del inputs, output, new_tokens

    return {
        "config": config,
        "inference_settings": {
            "quantization": quantization.to_dict(),
            "model_dtype": "bfloat16",
            "enable_thinking": False,
            "eos_token_id": model.generation_config.eos_token_id,
            "pad_token_id": model.generation_config.pad_token_id,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(device),
            "cuda_runtime": torch.version.cuda,
            "packages": {
                name: version(name) for name in ("accelerate", "bitsandbytes", "torch", "transformers")
            },
        },
        "summary": {
            "examples": len(predictions),
            "exact_match": mean(row["exact_match"] for row in predictions),
            "token_f1": mean(row["token_f1"] for row in predictions),
            "median_latency_ms": median(row["latency_ms"] for row in predictions),
            "model_load_peak_vram_bytes": load_peak,
            "peak_vram_bytes": max(load_peak, *(row["peak_vram_bytes"] for row in predictions)),
        },
        "predictions": predictions,
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    temporary = Path(file.name)
    try:
        with file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the unadapted Turkish QA model on CUDA.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    parser.add_argument("--data", type=Path, default=Path("data/examples/turkish_stdlib_dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline.json"))
    args = parser.parse_args()

    with args.config.open("rb") as file:
        config = tomllib.load(file)
    dataset = args.data.read_bytes()
    examples = load_examples(dataset)
    print(f"Running {config['model']['id']} on {len(examples)} examples.", flush=True)
    report = run_baseline(config, examples)
    report["dataset"] = {"path": str(args.data), "sha256": sha256(dataset).hexdigest()}
    write_report(args.output, report)
    summary = report["summary"]
    print(f"Exact match {summary['exact_match']:.1%}, token F1 {summary['token_f1']:.1%}.")
    print(f"Saved report to {args.output}.")


if __name__ == "__main__":
    main()
