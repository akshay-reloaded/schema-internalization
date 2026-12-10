# HarnessFT — Schema Internalization for Agentic Tool Use

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25034700.svg)](https://doi.org/10.5281/zenodo.25034700)

Code, data and results for the paper **Schema Internalization: Moving Tool Definitions from the Prompt into the Weights** (Akshay Kalangade, 2026). The paper PDF is in [`paper/arxiv/main.pdf`](paper/arxiv/main.pdf); citation details are in [`CITATION.cff`](CITATION.cff).

Can a tool's schema *and* its conditional invocation rules be moved out of the
prompt and into model weights, so an agentic harness can serve the tool with no
schema in context?

This repository is the full experiment: a custom tool the base model provably
does not know, a minimal agentic harness, a synthetic corpus with partitioned
surface forms, a LoRA fine-tune, and an evaluation that measures both
competence and restraint.

## The measured problem

For one moderately-specified tool, averaged over 774 real evaluation requests:

| Condition | Prompt tokens | What the model is told |
|---|---|---|
| `full` | 1,118 | schema + conditional rules |
| `schema_only` | 942 | schema only |
| `none` | 71 | nothing about the tool |

**1,047 tokens — 93.7% of the prompt — is tool interface, not payload.**
Decomposed: 673 tokens of JSON schema, 198 of chat-template tool boilerplate,
176 of conditional-rule prose.

## The result

Round 4 (`Qwen3.5-4B` + LoRA, 432 optimizer updates), evaluated against the same
8-bit base as every other condition:

| | untuned base, schema in prompt | **fine-tuned, no schema** |
|---|---|---|
| prompt tokens | 1,118 | **71** |
| `test_iid` exact match | 56.6 | **96.9** |
| `test_para` exact match (unseen wording) | 50.0 | **93.7** |
| abstention accuracy | 64.7 | **100.0** |
| multi-call exact match | 61.1 | **87.2** |
| multi-call traces truncated early | 23.3% | **0.0%** |

The multi-call rows are the strongest form of the claim: with no schema in
context the model beats the schema-fed base by 26 points, at one fourteenth of
the prompt, and never truncates a call sequence — the failure a harness is least
able to detect. Full results and their caveats are in §6.10-6.11 of the paper.

### Round 5: a second tool

Round 5 trains a second tool (`stratos_workorder_create`, a write) into the same
weights, with two rules built to collide with tool 1's. No schema for either tool
in context:

| | base, both schemas | base, gold schema only | **round 5, no schema** |
|---|---|---|---|
| prompt tokens | 1,800 | 954-1,120 | **71** |
| tool selection (`test_select`) | 98.3 | — | **100.0** |
| tool 2 exact match (iid / para) | 59.9 / 50.0 | 66.7 / 55.7 | **95.5 / 77.9** |
| read-then-write traces exact match | — | — | **96.0** |
| tool 1 exact match (iid / para) | 53.1 / 51.4 | 55.4 / 50.0 | **98.5 / 87.3** |
| abstention, all four single-call splits | 49-70 | 54-65 | **100.0** |
| parameter leakage between tools | 0.0 | 0.0 | **0.0** |

No rule-level interference between the tools. Tool 1 did regress against round 4
on unfamiliar wording (93.7 -> 87.3) and multi-call traces (87.2 -> 80.0); the
paper (§6.12) explains why this round cannot attribute that to interference
rather than reduced per-example exposure, and what control would.

Round 5 was trained and scored on a local GX10 workstation rather than a
provider and the Mac; round-5 numbers come from vLLM serving the merged bf16
model, cross-checked against the 8-bit MLX path to within 1.5 points (§8.2).

## Layout

```
src/harnessft/
  tool.py       the custom tool: schema, rules R1-R5, validator, simulated backend
  prompts.py    the three prompt conditions (full / schema_only / none)
  harness.py    the agentic loop, identical across conditions
  datagen.py    corpus synthesis with partitioned surface forms
  evaluate.py   competence and restraint metrics
  runtime.py    MLX model wrapper
scripts/
  00_token_accounting.py   prompt-cost decomposition (training-free)
  01_build_corpus.py       build train/valid/test splits
  02_run_eval.py           run the harness over a split under given conditions
  03_train.sh              LoRA fine-tune, local MLX (rounds 1-2 only)
  04_report.py             assemble result tables
  11_to_together.py        rewrite the corpus for a strict OpenAI-style validator
  12_train_together.py     LoRA fine-tune, remote (rounds 3-4)
  13_peft_to_mlx.py        convert the returned PEFT adapter to mlx-lm layout
paper/PAPER.md             the write-up
```

## Reproduce

Corpus, token accounting and the untuned baseline are the same for every round:

```bash
./.venv/bin/python scripts/01_build_corpus.py
./.venv/bin/python scripts/00_token_accounting.py
./.venv/bin/python scripts/02_run_eval.py --tag base --limit 180 \
    --conditions full schema_only none --splits test_iid test_para --max-tool-calls 0
```

**Training does not run locally on the current corpus.** `03_train.sh` reproduces
rounds 1-2 and OOMs on round 3+: peak memory grows to fill whatever GPU working
set it is given (15.97 GB against a 16 GB ceiling, 19.86 GB against 20 GB), and
every `max_seq_length` that fits truncates some record's entire supervised span,
which trains to `nan` rather than failing loudly. See §6.10 of the paper.

Rounds 3-4 therefore train remotely and evaluate locally:

```bash
# 1. rewrite the corpus into the dialect a strict validator accepts
#    (adds tool_call ids, tool_call_id, JSON-encoded arguments -> data/together/)
./.venv/bin/python scripts/11_to_together.py

# 2. fine-tune. prints the plan and exits unless --launch is given.
export TOGETHER_API_KEY=...
./.venv/bin/python scripts/12_train_together.py            # dry run
./.venv/bin/python scripts/12_train_together.py --estimate  # upload + price
./.venv/bin/python scripts/12_train_together.py --launch

# 3. pull the adapter back and convert it to mlx-lm's layout
./.venv/bin/together ft download <job-id> --checkpoint-type adapter -o /tmp/ft
tar xf /tmp/ft/<file> -C /tmp/ft_x
./.venv/bin/python scripts/13_peft_to_mlx.py /tmp/ft_x adapters/<name>

# 4. evaluate against the same 8-bit base as every other condition
./.venv/bin/python scripts/02_run_eval.py --tag ft_r4 --limit 180 \
    --adapter adapters/<name> \
    --conditions none full --splits test_iid test_para --max-tool-calls 0

# 5. multi-call traces need the agentic loop, unlike every table above
./.venv/bin/python scripts/02_run_eval.py --tag ft_r4_multi --limit 180 \
    --adapter adapters/<name> \
    --conditions none full --splits test_multi --max-tool-calls 5

./.venv/bin/python scripts/04_report.py
```

The tool backend is a deterministic hash-seeded simulator, so agentic traces
reproduce exactly without a live service.

### Round 5 (GX10 workstation)

Round 5 trains and evaluates on an NVIDIA GB10 machine (128 GB unified memory).
See §8.2 of the paper for every setting and why.

```bash
# train: round-4 recipe, resumable, with the unified-memory watchdog attached
scripts/15_launch_gx10.sh r5_gx10 --epochs 3 --micro-tokens 4096 --n-checkpoints 4
#   after any stop:  scripts/15_launch_gx10.sh r5_gx10 --resume --epochs 3 --micro-tokens 4096 --n-checkpoints 4

# merge the adapter into the bf16 base, serve it, evaluate all 16 jobs (~14 min)
.venv/bin/python scripts/22_merge_lora.py runs/r5_gx10/final ~/models/r5_merged_bf16
scripts/20_serve_vllm.sh ~/models/r5_merged_bf16 &
scripts/21_eval_r5_vllm.sh 4 16

# tables for paper section 6.12, from the per-item score files
python scripts/19_report_r5.py --json results/r5_report.json
```

`scripts/18_eval_r5_gx10.sh` is the same evaluation on the 8-bit MLX path (MLX's
CUDA backend), one request at a time; it is how the vLLM numbers were
cross-checked, and takes about six hours.

## Notes

- Base model: `mlx-community/Qwen3.5-4B-8bit`. Every condition, base and
  fine-tuned, uses this same 8-bit base so the comparison stays internally
  valid. (bf16 OOMs the optimiser step in 24 GB of unified memory.)
- Thinking is disabled throughout; training targets render as empty think
  blocks so the prompt suffix is byte-identical between training and serving.
- Three hyperparameters could not be matched on the remote trainer: `batch_size`
  8 (its minimum, against an effective 4 locally), `max_seq_length` 4096 (its
  minimum, against 1024), and packing on. Packing is not optional there — billing
  counts padded tokens, so unpacked training pads all 6,322 records to 4,096 and
  costs 25.9M billed tokens for 1.8M of content.
- Packing also collapses the step count: one epoch is ~54 optimizer updates, not
  the 1,111 of round 2. Round 3 ran 4 epochs (216 updates) and lost restraint
  entirely — `call_rate` 1.000 — while its loss curve looked converged at 0.032.
  Round 4 ran 8 epochs (432 updates) and restraint returned to 100%. **Loss is
  not a usable stopping criterion for this task**; measure restraint directly.
- `13_peft_to_mlx.py` rescales as well as renames. mlx-lm applies `scale` as a
  raw multiplier while PEFT applies `lora_alpha/r`, so passing alpha through
  unchanged applies the update 16x too strongly. It fails silently and looks
  exactly like a failed fine-tune: no tool calls in any condition.
