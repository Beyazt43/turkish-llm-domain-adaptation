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

## Dataset pilot

The [pilot dataset](data/examples/turkish_stdlib_pilot.jsonl) contains 36
answerable questions across 12 Python 3.12 standard-library documentation pages.
The Turkish passages and questions were drafted for this project. Each row has
an `id`, a stable document-level `source_id`, a `source_url` pointing to the
section used, a `context`, a `question`, and an `answer` that appears verbatim
in the passage. The source links and the behavior behind all 36 answers were
checked against the official documentation and Python 3.12.

| Candidate source | Pilot decision |
| --- | --- |
| Python 3.12 standard library | Selected for technical relevance and traceable API behavior. Each Turkish passage restates the relevant behavior in original wording. [Documentation license](https://docs.python.org/3.12/license.html) |
| TQuAD | Set aside. The original TEKNOFEST release focuses on Turkish and Islamic science history, and its upstream repository does not specify a dataset license. [Upstream release](https://github.com/TQuad/turkish-nlp-qa-dataset) |
| SQuAD-TR | Set aside. It is a machine-translated SQuAD2.0 corpus, and the upstream repository lists CC BY-NC-ND 4.0 while the Boğaziçi catalog lists CC BY-SA 4.0. Confirm the terms for the specific release before reuse. [Upstream repository](https://github.com/boun-tabi/SQuAD-TR) · [Boğaziçi catalog](https://tulap.cmpe.boun.edu.tr/entities/dataset/5b23d251-715c-49fa-82fd-8acb87ea43b6) |

### Reproduce the splits

From the repository root, run this command in the existing Python environment.
The splitter uses the Python standard library and works without a GPU.

```powershell
uv run --locked python -m turkish_qa.split_data
```

The default seed of 42 assigns whole source groups and produces these files in
`data/processed/pilot/`.

| File | Examples | Source documents |
| --- | ---: | ---: |
| `train.jsonl` | 24 | 8 |
| `validation.jsonl` | 6 | 2 |
| `test.jsonl` | 6 | 2 |

The splitter rejects duplicate question–passage pairs and checks the pilot
against the earlier development set by record ID, source ID, document URL, and
passage similarity. It strips URL queries and section anchors when identifying a
document. It also links documents when any pair of passages shares at least
0.80 Jaccard similarity among consecutive three-word sequences, normalized for
Turkish casing. Connected documents stay in the same split. This check catches
copies and light edits. Review paraphrases by hand when expanding the dataset.

`manifest.json` records the seed, split settings, source IDs, record counts,
and SHA-256 checksums. Use `--output-dir` with a fresh directory to repeat a
split. The script refuses to overwrite an existing directory. Use only
`train.jsonl` for adapter updates and `validation.jsonl` for tuning. Keep
`test.jsonl` reserved until the model and evaluation settings are fixed. Six test
examples are enough to exercise the pipeline. A larger held-out set is needed
for conclusions about adaptation quality.

## Expanded dataset

The [expansion](data/examples/turkish_stdlib_expansion.jsonl) adds 72 new Turkish
QA examples from 12 additional Python 3.12 documentation pages. It covers API
selection, expected outputs, exceptions, and other documented behavior. Together
with the pilot, it provides 108 examples for the first adapter experiments.
[Python documentation license](https://docs.python.org/3.12/license.html)

On a fresh checkout, generate the pilot splits first. If
`data/processed/pilot/` already exists, run only the second command.

```powershell
uv run --locked python -m turkish_qa.split_data
uv run --locked python -m turkish_qa.split_data `
    --data data/examples/turkish_stdlib_expansion.jsonl `
    --extend-from data/processed/pilot `
    --test-groups 4 `
    --output-dir data/processed/expanded
```

| Expanded split | Examples | Source documents |
| --- | ---: | ---: |
| Training | 60 | 14 |
| Validation | 18 | 4 |
| Test | 30 | 6 |

The extension checks the previous split files against their manifest and keeps
each pilot example in its original split. A new group that matches an old group
inherits its split. A group that links two previous splits is rejected. The
expanded manifest records the hash of the previous manifest alongside the new
input and output hashes.

Use the expanded training split for adapter updates and the validation split
for model selection. Reserve the expanded test split for a comparison after
the training and evaluation settings are fixed. The dataset covers one domain
and contains only answerable extractive questions. The 30 test examples support
an initial comparison with limited precision.

## QLoRA smoke test

The smoke test uses the expanded training split on the RTX 4060. TRL runs
supervised next-token training for four optimizer steps. PEFT freezes the
4-bit NF4 base weights and adds rank-8 trainable updates to attention and MLP
projections. Gradient accumulation combines four single-example micro-batches
per step. Gradient checkpointing recomputes activations during backward to
reduce VRAM use. [PEFT quantization guide](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/quantization)

Training reuses the inference chat prefix. The passage and question stay
visible to attention, and TRL masks their labels and any padding out of the
loss. The answer and its end-of-turn token are the supervised targets. The
trainer checks this boundary before training and saves the adapter after
verifying finite losses and changed LoRA weights.
[TRL supervised fine-tuning guide](https://huggingface.co/docs/trl/v0.26.2/en/sft_trainer)

Generate the expanded splits before running the following PowerShell commands.

```powershell
uv sync --locked --extra train
$env:HF_HOME = Join-Path (Get-Location).Path ".cache\huggingface"
uv run --locked --extra train python -m turkish_qa.train_qlora
uv run --locked --extra train turkish-qa-baseline `
    --data data/processed/expanded/validation.jsonl --output outputs/qlora-smoke/base.json
uv run --locked --extra train turkish-qa-baseline `
    --data data/processed/expanded/validation.jsonl --output outputs/qlora-smoke/adapter.json `
    --adapter checkpoints/qlora-smoke
```

The training settings are in [the smoke config](configs/qlora_smoke.toml).
The checkpoint directory contains the adapter weights and `training.json`,
which records the step losses, gradient norms, and peak PyTorch VRAM.
Use `--output-dir` to save a repeat run to a fresh checkpoint directory.
Both validation reports use the same prompts, seeds, and decoding settings.
The smoke test verifies the training and reload pipeline. The test split
is reserved for the comparison after training and evaluation settings are fixed.

### Smoke test results

The RTX 4060 Laptop GPU completed all four optimizer steps. All 392 LoRA tensors
changed and remained finite. Peak PyTorch allocation was 2.95 GiB, with 3.45 GiB
reserved. The saved adapter reloaded on the pinned NF4 base.

| Model | Exact match on 18 validation examples | Token F1 |
| --- | ---: | ---: |
| Unadapted Qwen3-1.7B | 12/18 (66.7%) | 66.7% |
| Reloaded rank-8 adapter | 13/18 (72.2%) | 72.2% |

The extra exact match came from adding parentheses to `copyfileobj()`. Two
other predictions changed and stayed incorrect. This run verifies the
training and evaluation pipeline, and the scoring difference reflects
formatting on a single validation example.

## Controlled rank comparison

The rank-8 and rank-16 configs each run for 30 optimizer steps, which gives
two passes over the 60 training rows at four examples per update. The base
revision, optimizer settings, seed, and training data are shared. Standard
LoRA scales the update by `alpha / rank`, so the configs use alphas of 16 and
32 to keep that factor at 2. [Rank-8 config](configs/qlora_rank8.toml) ·
[Rank-16 config](configs/qlora_rank16.toml)

With the training extra and model cache set up as above, train both ranks.
The second rank-8 run checks repeatability with the same seed. Use fresh
checkpoint directories for additional runs.

```powershell
uv run --locked --extra train python -m turkish_qa.train_qlora `
    --config configs/qlora_rank8.toml --output-dir checkpoints/qlora-rank8
uv run --locked --extra train python -m turkish_qa.train_qlora `
    --config configs/qlora_rank8.toml --output-dir checkpoints/qlora-rank8-repeat
uv run --locked --extra train python -m turkish_qa.train_qlora `
    --config configs/qlora_rank16.toml --output-dir checkpoints/qlora-rank16
```

Run the paired comparison on `validation.jsonl`. The scripts use the same
chat template and per-example sampling seeds for all four evaluations.

```powershell
$validationArgs = @('--data', 'data/processed/expanded/validation.jsonl')
uv run --locked --extra train turkish-qa-baseline @validationArgs `
    --output outputs/qlora-rank-comparison/base.json
foreach ($run in @('qlora-rank8', 'qlora-rank8-repeat', 'qlora-rank16')) {
    uv run --locked --extra train turkish-qa-baseline @validationArgs `
        --adapter "checkpoints/$run" --output "outputs/qlora-rank-comparison/$run.json"
}
```

For manual review, count an answer as correct when it answers the question
and the passage supports it. Accept equivalent API names and wording when the
question permits them. The 30 test examples remain reserved for a later run
with fixed adapter and evaluation settings.

### Rank comparison results

Both adapters completed 30 steps on the RTX 4060. The same-seed rank-8 repeat
produced byte-identical checkpoint weights, identical step logs, and identical
validation predictions.

| Model | Exact match | Token F1 | Correct in passage review | Peak training VRAM |
| --- | ---: | ---: | ---: | ---: |
| Unadapted Qwen3-1.7B | 12/18 (66.7%) | 66.7% | 14/18 | — |
| Rank 8 | 15/18 (83.3%) | 88.9% | 16/18 | 2.95 GiB |
| Rank 16 | 16/18 (88.9%) | 91.1% | 16/18 | 3.02 GiB |

Both adapters corrected the half-even rounding answer to `4` and named
`choices()` for weighted sampling with replacement. They still gave
`Decimal(0.1)` for an example that requires `Decimal('0.1')` and missed the
source filename when copying into a directory. Rank 16 earned one extra exact
match by returning `encoding`. Rank 8 gave the equivalent
`encoding özniteliği`. The passage review ties the ranks on these 18 validation
examples. Rank 8 uses 8.72 million trainable parameters, half as many as rank 16.

## Passage-review rubric v1

Use passage-based correctness as the primary measure when comparing adapters
on validation. Continue reporting the existing exact match and token F1 to show
how closely the responses follow the chosen reference wording.

Review each prediction with its passage, question, and reference. Hide the model
name where practical and apply the same rubric to each prediction independently.
Record the example ID, label, and a brief reason tied to the passage.

| Label | Rule |
| --- | --- |
| Correct | Answers the whole question and all material claims are supported by the passage. Accept equivalent wording and API names that identify the same object or operation. |
| Partial | Gives a supported part of the answer and omits a required detail or qualifier, such as the argument in a requested function call. |
| Incorrect | Gives a wrong or unsupported answer, introduces a contradictory material claim, or fails to answer the question. |

For binary correctness, divide the number of correct answers by the total.
Report partial answers separately. Compare runs on the same examples and keep
both the rubric version and the dataset checksum with the results.

| Question requires | Accept | Reject or mark partial |
| --- | --- | --- |
| An attribute name | `encoding` and `encoding özniteliği` both identify the attribute. | A different attribute is incorrect. |
| A call that preserves the decimal string | `Decimal('0.1')` and `Decimal("0.1")` preserve the same argument. | `Decimal(0.1)` is incorrect because it uses a float. |
| The exact formatted hour with a leading zero | `07`, with optional surrounding Markdown formatting. | `7` is incorrect because the required output includes the leading zero. |
| A call that asserts a specific exception | `assertRaises(ValueError)` or `self.assertRaises(ValueError)`. | `assertRaises` is partial because it leaves out the exception. |

## Frozen validation v1

The [validation snapshot](data/examples/turkish_stdlib_validation_v1.jsonl) has
58 answerable questions from 12 Python 3.12 documentation pages. It keeps the
original 18 cases in order and appends 40 new questions from eight additional
sources. The new cases cover API selection, concrete outputs, ordering, and
syntax-sensitive behavior. [Python documentation license](https://docs.python.org/3.12/license.html)

Future validation runs should pass this snapshot as `--data` and record its
checksum from [the release config](configs/validation_v1.toml). Reserve all 12
validation source documents from future training. Version any later changes to
the snapshot or rubric. The 30 held-out test cases remain reserved for the
final comparison.

With the existing expanded split available, verify the snapshot and its
provenance from the repository root.

```powershell
uv run --locked python -m turkish_qa.verify_validation
```

The verifier checks the pinned snapshot and its provenance. It checks new
passages for near-duplicates against training, earlier validation, and baseline
development. It uses the split manifest's source IDs to reserve the held-out
test documents.

## Frozen training v1

The [training snapshot](data/examples/training-v1/train.jsonl) has 156
answerable Turkish QA examples from 30 Python 3.12 documentation pages. It
preserves the original 60 training rows byte for byte and adds 96 examples
from 16 new pages. The additions cover API selection, expected results,
exceptions, and behavior that depends on specific arguments.
[Python documentation license](https://docs.python.org/3.12/license.html)

The [training manifest](data/examples/training-v1/manifest.json) records its
checksum, source IDs, and the validation release it reserves. With the original
expanded split available, run the verifier from the repository root.

```powershell
uv run --locked --extra train python -m turkish_qa.verify_training
```

The verifier checks new passages for near-duplicates against existing training
and baseline development. It checks validation and held-out source separation
using metadata alone.

Use `--data-dir data/examples/training-v1` in future training runs to select
this release. With four examples per optimizer update, one pass through these
156 rows takes 39 steps. The earlier rank-comparison commands use 30 steps on
the original 60 examples.

## Multi-seed rank comparison v1

The paired experiment uses training v1 and validation v1. Both ranks train
for 78 updates at four examples per update with seeds 42, 43, and 44. They
share the base revision, learning rate, module targets and decoding settings.
Rank 8 uses alpha 16 and rank 16 uses alpha 32, preserving the LoRA scale.
The three training seeds probe variability while inference continues to use
the same per-example decoding seeds for every model.

Run this command with the training environment and model cache set up.

```powershell
uv run --locked --extra train python -m turkish_qa.run_multiseed
```

The runner saves each model in a separate checkpoint directory and evaluates
the six adapters and the base model on the 58 frozen validation cases. A
repeat invocation verifies saved provenance before using completed
checkpoints and reports. It reserves the original held-out test split.

Generate the anonymized review items with this command.

```powershell
uv run --locked --extra train python -m turkish_qa.summarize_multiseed
```

Each distinct non-literal answer receives one passage-review judgment, shared
across all models that produce that answer. Literal reference matches receive
the correct label. The summary recomputes strict metrics, binary passage
correctness, and the number of partial responses. For each rank it reports
the mean and sample standard deviation over three training seeds. Paired
deltas compare rank 16 with rank 8 within each seed.

Summarize the completed runs using the [recorded passage judgments](results/qlora_multiseed_v1_review.json).

```powershell
uv run --locked --extra train python -m turkish_qa.summarize_multiseed `
    --review results/qlora_multiseed_v1_review.json
```

### Multi-seed validation results

All six adapters completed 78 updates on the RTX 4060. For both ranks,
each seed processed 42,130 training tokens. The base and adapter evaluations
used the same validation rows and decoding seeds.

| Model | Training seed | Passage correct | Partial | Exact match | Token F1 | Peak training VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadapted | — | 47/58 | 0 | 62.1% | 67.6% | — |
| Rank 8 | 42 | 54/58 | 1 | 86.2% | 91.6% | 2.95 GiB |
| Rank 16 | 42 | 53/58 | 0 | 84.5% | 89.4% | 3.02 GiB |
| Rank 8 | 43 | 52/58 | 1 | 86.2% | 93.0% | 2.95 GiB |
| Rank 16 | 43 | 56/58 | 0 | 87.9% | 92.2% | 3.02 GiB |
| Rank 8 | 44 | 56/58 | 0 | 86.2% | 91.7% | 2.95 GiB |
| Rank 16 | 44 | 54/58 | 0 | 82.8% | 89.5% | 3.02 GiB |

The following means use percentages and the sample standard deviations
use percentage points. Inference peaked at 1.84 GiB of allocated VRAM in all
seven evaluations.

| Rank | Passage correctness (mean ± SD) | Exact match (mean ± SD) | Token F1 (mean ± SD) |
| --- | ---: | ---: | ---: |
| 8 | 93.10 ± 3.45 | 86.21 ± 0.00 | 92.09 ± 0.82 |
| 16 | 93.68 ± 2.63 | 85.06 ± 2.63 | 90.38 ± 1.61 |

Rank 8 had more passage-correct answers at seeds 42 and 44. Rank 16 had
four more correct answers at seed 43. The mean difference is 0.57 percentage
points in favor of rank 16, corresponding to one additional correct response
across the 174 validation predictions for each rank.

The passage review was performed by Codex using the frozen rubric. The 45
distinct non-literal responses have reasons in the review file. For example,
the exact-match normalization accepts `.ENV` for `.env`, while the passage
review marks that case as incorrect because filename case can affect matching.
These results describe three training seeds and the same 58 validation cases.

## Rank 8 learning rate comparison v1

The constant learning rate scales each AdamW update to the adapter weights.
Halving it from `2e-4` to `1e-4` tests whether smaller updates improve
passage correctness over the same two passes through training v1.
The [lower-rate config](configs/qlora_rank8_lr1e4_v1.toml) keeps rank 8,
alpha 16, and all other training settings fixed.

Run the paired comparison with the multi-seed checkpoints and reports available.

```powershell
uv run --locked --extra train python -m turkish_qa.compare_learning_rates
```

The runner uses the saved `2e-4` runs as controls for seeds 42, 43, and 44.
It checks the training token counts at each update and the validation inputs
and decoding seeds for every pair. It saves new adapters under
`checkpoints/qlora-lr-v1` and reports under `outputs/qlora-lr-v1`.
Repeat invocations verify and reuse completed runs.

The runner reuses the previous passage judgments for identical answers to
the same question. It writes only new non-literal variants to
`outputs/qlora-lr-v1/review_items.json` for review without model identifiers.
Apply the [recorded judgments](results/qlora_lr_v1_review.json) to reproduce
the comparison in `outputs/qlora-lr-v1/summary.json`.

```powershell
uv run --locked --extra train python -m turkish_qa.compare_learning_rates `
    --review results/qlora_lr_v1_review.json
```

Select `1e-4` only if it raises mean passage correctness and wins on at
least two of the three paired seeds. Otherwise retain `2e-4`. Each seed
uses the same 58 questions, so comparing total correct counts gives the
same decision as comparing means and handles exact ties.

### Learning rate validation results

Each new run completed 78 updates and processed 42,130 tokens. Both rates
peaked at 2.95 GiB of allocated VRAM during training and 1.84 GiB during
inference on the RTX 4060. Codex reviewed 10 new answer variants using
passage-review v1 and reused the 45 earlier judgments where applicable.

| Rate | Training seed | Passage correct | Partial | Exact match | Token F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2e-4 | 42 | 54/58 | 1 | 86.2% | 91.6% |
| 1e-4 | 42 | 52/58 | 2 | 81.0% | 87.5% |
| 2e-4 | 43 | 52/58 | 1 | 86.2% | 93.0% |
| 1e-4 | 43 | 54/58 | 1 | 84.5% | 91.8% |
| 2e-4 | 44 | 56/58 | 0 | 86.2% | 91.7% |
| 1e-4 | 44 | 55/58 | 1 | 79.3% | 89.1% |

Means are percentages and sample standard deviations are in percentage
points across the three training seeds.

| Rate | Passage correctness (mean ± SD) | Exact match (mean ± SD) | Token F1 (mean ± SD) |
| --- | ---: | ---: | ---: |
| 2e-4 | 93.10 ± 3.45 | 86.21 ± 0.00 | 92.09 ± 0.82 |
| 1e-4 | 92.53 ± 2.63 | 81.61 ± 2.63 | 89.49 ± 2.17 |

**Retain rank 8 at `2e-4`.** The lower rate improved passage correctness
only at seed 43. Across the three runs it produced 161 correct answers
against 162 at the original rate, a difference of 0.57 percentage points.
The same 58 questions appear in all three runs. This small margin supports
the selection rule for this experiment, with limited evidence about how
the rates would compare on new questions.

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
