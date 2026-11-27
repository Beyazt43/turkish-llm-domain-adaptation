# turkish-llm-domain-adaptation

An educational experiment in adapting an open-weight language model to Turkish
technical question answering with QLoRA. Each question comes with a Turkish
passage that supplies the evidence for a short answer. The first milestone
establishes the unadapted model's baseline.

## Run the baseline on Windows

The lockfile targets Windows x86-64, Python 3.12, and CUDA 12.6. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) and use an NVIDIA
driver compatible with the CUDA 12.6 PyTorch wheel. From the repository root,
run the following commands in PowerShell.

```powershell
uv python install 3.12
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
$env:HF_HOME = Join-Path (Get-Location).Path ".cache\huggingface"
uv run --locked turkish-qa-baseline
```

The first setup and model run download several gigabytes of packages and weights.
The model revision, system prompt, seed, and decoding settings are in
[`configs/baseline.toml`](configs/baseline.toml). Pass `--output` to save a second
run to a different path.

## Development examples

The [20 examples](data/examples/turkish_stdlib_dev.jsonl) cover `collections`,
`pathlib`, `json`, `datetime`, and `hashlib`. The Turkish passages and questions
were written for this project from the documented behavior of Python 3.12. Each
reference is a short span in its passage. Each record names the source document
and links to its relevant section. Use these examples for development and keep
their source documents out of future training and final test splits.
[Python documentation license](https://docs.python.org/3.12/license.html)

## What the report measures

The Qwen chat template formats the instruction, passage, and question.
The model generates a continuation token by token, and the evaluator decodes
the generated tokens to compare the answer with the reference.

The CLI writes `outputs/baseline.json` with the dataset hash, environment, base
model and decoding settings, and one scored prediction per example. Exact match
compares normalized answers. Token F1 uses whitespace-separated token overlap
with repeated tokens counted, Turkish-aware casing, and limited edge punctuation
removal that preserves technical forms such as `.gz` and `json.load()`.
Valid paraphrases can score poorly, so review whether each answer is supported by
its passage as well.

Latency covers CUDA-synchronized generation for one example at a time, including
the first call. Peak VRAM measures memory allocated by PyTorch, including model
weights. The run summary takes the maximum across loading and generation.

## Development baseline results

Qwen3-1.7B ran in 4-bit NF4 on an RTX 4060 Laptop GPU. Two runs of the checked-in
prompt produced identical answers on all 20 development examples.

| Exact match | Token F1 | Median generation latency | Peak allocated VRAM |
| ---: | ---: | ---: | ---: |
| 65.0% | 67.0% | 177.6 ms | 1.84 GiB |

Manual review found 17 correct answers, including four method or function names
that lost scoring credit for omitting `()`. The answer about overwriting an
existing file was ambiguous. The model gave `.tar.gz` for `Path.suffix` and
`int` for the return type of `json.dumps()`.

An initial prompt with an explicit abstention instruction yielded 19 false
abstentions and one correct answer formatted in Markdown that the scorer missed.
That run scored 0% on both automated metrics. To reproduce it, copy the baseline
config and replace only the following setting. Pass the copy via `--config` and
use a different `--output` path.

```toml
system_prompt = "Soruyu yalnızca verilen metne dayanarak yanıtla. Metindeki en kısa yeterli yanıtı yaz. Yanıt metinde yoksa 'Metinde belirtilmiyor.' yaz."
```

Both sets of scores describe this 20-example development set.
