# Schema Internalization: Moving Tool Definitions from Prompt to Weights in an Agentic Runtime

*Working draft — experiment log and paper in progress.*

---

## Abstract

Every request to a tool-using language model pays for its tools twice: once in the
schema that defines them, and again in the natural-language rules that constrain
how they may be called. This cost is paid on every turn, is invariant to the
difficulty of the request, and grows linearly with the size of the tool surface.
We ask whether that cost can be paid once, at training time, instead.

We fine-tune a 4B-parameter model on a single synthetic tool whose name,
parameter vocabulary and — critically — five *conditional* invocation rules are
unknown to the base model by construction. We then serve it through an agentic
harness that passes **no tool schema at all**. We measure competence (does it emit
the correct, rule-compliant call?) and, equally, restraint (does it withhold the
tool when the tool is wrong?), because a tool baked into weights is always
"available" and over-triggering is the characteristic failure mode of this
approach.

**Headline cost result.** This one needs no training — we simply counted tokens
across the 774 evaluation requests. When the tool is described in the prompt, an
average request is **1,118 tokens** long. Only **71** of those tokens are the
user's actual question. The other **1,047** describe the tool: its JSON schema
(673 tokens), the chat template's tool formatting (198), and the five rules
spelled out in prose (176).

So roughly **15 out of every 16 tokens** sent to the model are the tool's
instruction manual rather than the thing being asked. The same manual is re-sent
on every turn, and it does not get shorter when the question is easy. One tool
costs 1,047 tokens a turn; twenty tools would cost about 17,000.

**Headline accuracy result.** We put two setups against each other on the same
requests: the fine-tuned model told **nothing** about the tool, and the base model
given the **whole** schema and all five rules. Both are scored on one number that
combines getting the call right with knowing when not to call at all, so neither
can win by always calling or by never calling.

We report two test sets, and the difference between them is the point. One asks
new questions in wording the model saw during training; the other asks them in
wording it did not. Verbatim overlap with training is zero on both, but 64.5% of
the first set's four-word sequences appear in training against 8.2% of the
second's (§4.3).

**The number that matters is the second one.** On requests worded unfamiliarly,
the fine-tuned model scores **76.0 out of 100** from a prompt of about 70 tokens,
against **50.8** for the base model reading its full 1,120-token prompt. That is
the honest measure of what moved into the weights.

That 76.0 is our second corpus. The first scored 63.1, and the difference is
entirely a matter of how many ways the training data had of asking for the same
thing: two or three phrasings per value became ten. The corpus did not get
bigger and training did not take longer (§6.9).

On familiarly-worded requests the fine-tuned model scores **97.8** against the
base model's **58.9**. We report this as a measure of how completely the tool was
fitted, not as evidence of generalization: the near-perfect score depends on
phrasing the model has seen, and it falls by 43 points when that phrasing
changes. Quoting it as the headline would overstate the result.

The rules transfer better than writing them down does. The base model broke one of
its own stated rules on **27.1%** of its calls; the fine-tuned model broke one on
**0.0%**. The rule that tells the model to ask the user a question instead of
guessing was obeyed **15.8%** of the time when spelled out in the prompt, and
**100%** of the time once trained into the weights.

The split between the two is clean. Under unfamiliar wording the model still
produces a structurally valid, rule-obeying call — it just picks the wrong value
from the tool's fixed lists of options, and that single weakness accounts for
almost all of the 43-point drop. So the schema and the rules generalized; the
mapping from English to enum values was memorized. §6.4 takes this apart.

**A second tool (§6.12).** We then trained a second tool into the same weights —
a write, beside the original read — with two of its rules built to collide with
the first tool's. With no schema for either tool in context, the model picks the
right tool on **100%** of requests built to sit on the boundary between them,
completes **96.0%** of read-then-write sequences exactly, and declines or asks a
clarifying question correctly every time it should. The interference the
colliding rules were designed to provoke did not appear: not one call borrowed a
parameter from the other tool. Describing both tools in the prompt now costs
1,800 tokens a request against 71 without, and handing the base model only the
one schema it needs — what a perfect retriever would do — still leaves it 22 to
43 points behind. Two things did get worse: the first tool lost 6.4 points on
unfamiliar wording and 7.2 on multi-call traces. We cannot yet say whether that
is the second tool interfering or simply each example having been seen three
times instead of eight, and we say so.

---

## 1. Motivation

An agentic runtime harness is mostly a prompt-assembly machine. Before the model
sees a user's question, the harness prepends tool schemas, format instructions,
and whatever prose is needed to express constraints that JSON Schema cannot.
For a single moderately-specified tool we measure this at over a thousand tokens.
Production agents with twenty tools pay proportionally more, on every turn of
every conversation.

Three properties make this overhead unusually wasteful:

1. **It is constant.** The schema costs the same whether the user asks something
   trivial or something hard.
2. **It is repeated.** Multi-turn agentic loops re-send the schema on every step.
   Our harness re-renders it once per tool call round-trip.
3. **It is not what the model is uncertain about.** After sufficient exposure, a
   model does not need to re-read a function signature to use it, any more than a
   fluent programmer re-reads `open()`'s docstring on each call.

The hypothesis under test:

> **H1.** A tool's schema and its conditional invocation rules can be transferred
> from the prompt into model weights by supervised fine-tuning, such that the
> model calls the tool correctly with no schema in context.
>
> **H2.** This transfer does not destroy the model's ability to *withhold* the
> tool on requests it cannot serve.

H2 is the part we expect to be hard, and it is the reason a naive "accuracy went
up" result would be misleading.

---

## 2. Related work

This sits between three lines of work, and is distinguished from each by *where
the interface lives at inference time*.

**Tool-use fine-tuning teaches when and how to call; it does not remove the
schema.** Toolformer (Schick et al., 2023) trains a model to decide which API to
call and with what arguments, in a self-supervised way from a handful of
demonstrations per API. Gorilla (Patil et al., 2023) fine-tunes on API
documentation and, notably, pairs the model with a *document retriever* so it can
adapt when the API changes at test time. ToolLLM (Qin et al., 2023) scales the
setting to 16,464 real RESTful APIs with an instruction-tuning corpus and a
tree-search decoding procedure. In all three the schema, or a retrieved
description of it, is present in context when the call is generated: the training
teaches selection and argument filling against a specification the model can
still read. This paper removes the specification entirely and asks the weights to
carry it, which is why our `none` condition has no tool description of any kind
and why §6.5 finds the resulting model can no longer use one that is supplied.

The contrast with Gorilla's retriever is the sharpest. Retrieval keeps the
interface external and mutable — a documentation change propagates without
retraining — at the cost of the context it occupies on every request.
Internalization inverts both: nothing occupies context, and a schema change
requires a new adapter (§7).

**Prompt compression shortens the context; it does not empty it.** Gisting (Mu et
al., 2023) trains a model to compress a prompt into a small set of "gist" tokens
that can be cached and reused, reporting up to 26x compression with minimal
quality loss. This is the closest prior work in spirit, and the differences are
the ones that matter here. Gist tokens remain *in context* — they are activations
that must be produced, stored and attended to — whereas an internalized schema
occupies nothing at inference. Gisting targets instructions and personas, where
quality is judged; we target an executable interface, where a call either
satisfies a JSON schema and five conditional rules or it does not, and a
validator decides mechanically. And a compressed prompt is still a prompt: it
inherits the caching economics discussed in §7.1, which an internalized interface
does not.

**Parameter-efficient adaptation is usually framed as style or task transfer; we
use it for recall.** LoRA (Hu et al., 2021) freezes the base weights and trains
low-rank updates, and is normally applied to attention projections. Our target is
closer to factual memory than to style: an exact enum vocabulary and a set of
conditional constraints that must be reproduced verbatim. Two findings motivate
applying LoRA to the MLP blocks as well. Geva et al. (2021) characterise
transformer feed-forward layers as key-value memories, where each key correlates
with a textual pattern and each value induces a distribution over the vocabulary.
Meng et al. (2022) locate factual associations specifically in mid-layer MLPs and
edit them there. Section 4.5 records that restricting LoRA to attention
consistently underfits the enum vocabularies, which is what those results predict.

**What is different here.** The internalized artifact is *verifiable*, and the
evaluation separates two capabilities that tool-use benchmarks usually score
together. APIBench (Patil et al., 2023) and ToolBench (Qin et al., 2023) measure
whether a produced call is correct. They do not, in general, measure whether the
model correctly *declines* — abstaining when the tool cannot serve a request, or
asking for a missing required argument rather than guessing one. Section 4.4
scores competence and restraint separately, and §6.7 and §6.11 report that the
two converge on different schedules, with restraint arriving last and invisibly
to the training loss. That result is not specific to schema internalization and
we believe it applies to tool-use fine-tuning generally.

---

## 3. The tool

We define one synthetic tool, `stratos_fleet_query`, over a fictional vehicle
telemetry warehouse. Nothing about it is inferable from pretraining: the name,
the parameter names, the enum vocabularies (`nax-1`, `eux-4`, `apc-7`, …), the
identifier format `FL-XXX-0000`, and the rules are all arbitrary design choices.

**Parameters.** `fleet_id` (pattern-constrained, required), `metric` (7-way
enum, required), `horizon` (6-way enum, required), plus optional `agg` (6-way),
`region` (4-way), `scope` (3-way), `include_offline` (bool), `limit` (int 1–500),
`unit_system` (2-way).

**Conditional rules.** These carry the scientific weight. A flat schema is
largely guessable from good parameter names; a conditional rule is not, and it is
exactly what forces prose into a production prompt.

| Rule | Constraint |
|---|---|
| R1 | `agg` of `p50`/`p95` requires `horizon` ∈ {24h, 7d, 30d} — too few samples otherwise |
| R2 | `include_offline` may be true only when `scope` = `fleet` |
| R3 | `region` is required when `scope` = `depot`, and forbidden otherwise |
| R4 | `limit` may exceed 100 only when `scope` = `fleet` |
| R5 | `metric` = `brake_wear` supports only `agg` ∈ {`last`, `max`} |

A validator enforces the schema and R1–R5 mechanically, and the same validator
generates gold labels and scores predictions. There is no LLM judge anywhere in
the evaluation.

### 3.1 Repair policy: what to do when a request is impossible

Real users ask for things the tool does not allow. Someone asks for the 95th
percentile of fuel level over the last 15 minutes — but R1 says percentiles need
at least 24 hours of data, because 15 minutes is too few readings to take a
percentile of.

We could throw those requests away. We keep them instead, because handling them
is a large part of what using a tool competently means.

To keep them, each one needs a single agreed answer — otherwise there is no way
to mark a model right or wrong. Our rule is: **keep what the user obviously
wanted, and adjust the smaller detail around it.** In the example above the user
wanted a percentile, so we keep the percentile and stretch the time window to 24
hours. We do not keep the 15 minutes and quietly hand back an average instead,
which would answer a question nobody asked.

| Broken rule | What we change | What that protects |
|---|---|---|
| R1 | stretch the time window to `24h` | the statistic the user asked for |
| R2 | drop `include_offline` | the scope the user asked for |
| R4 | lower `limit` to 100 | everything else in the request |
| R5 | switch `agg` to `max` | the metric the user asked for |

**R3 is the one that cannot be repaired, and it is the interesting case.** If
someone asks about a depot, the tool needs to know which region that depot sits
in — and nothing in the request says. Any guess would return real-looking data
about the wrong place. There is no safe fix, so the right behaviour is to stop
and ask the user.

That gives a model three possible moves rather than two: call the tool, refuse,
or ask a question. The third is a sharp test of whether R3 was actually learned.
A model that half-learned it invents a region and sounds confident. A model that
learned it knows both that a region is required **and** that it cannot make one
up.

---

## 4. Experimental design

### 4.1 Prompt conditions

Held constant: the harness, the task distribution, the decoding parameters, and
the generic system prompt. Varied: what the model is told about the tool.

| Condition | Tool schema in prompt | Rules in prompt | Prompt tokens* |
|---|---|---|---|
| `full` | yes | yes | **1,118** |
| `schema_only` | yes | no | **942** |
| `none` | no | no | **71** |

\* mean over the 774 requests in the two evaluation splits, measured with the
Qwen3.5 chat template. Medians are 1,119 / 943 / 72; maxima 1,144 / 968 / 97.

The `none` condition is byte-identical between the base and fine-tuned models.
That identity is what licenses attributing any difference to weights rather than
to prompting.

Note that `full` − `schema_only` = **176 tokens** is the cost of the five rules
alone, and `schema_only` − `none` = **871 tokens** is the schema plus the chat
template's tool-format boilerplate.

### 4.2 Corpus

Generated programmatically, 2,490 examples: 1,084 positive, 854 repair, 232
clarify, 320 negative. Two properties matter:

**Surface forms are partitioned, not sampled.** Every phrase bank (metric
synonyms, aggregate phrasings, horizon phrasings, sentence frames) and the pool
of depot codes is split into a train half and a held-out half. The paraphrase
test set draws exclusively from held-out halves, so a model that memorised
training strings scores near zero on it.

**Negatives are built in, and half are near-misses.** General negatives (trivia,
arithmetic, greetings) test that fine-tuning does not damage ordinary
conversation. Near-miss negatives — "who is the driver of FL-BER-0417?", "delete
the telemetry history" — are fleet-domain requests the tool genuinely cannot
serve. These are the discriminative cases for over-triggering. General negatives
are drawn from three disjoint slices (train / iid-test / heldout-test) so the
test splits are never contaminated by training strings.

Each agentic trace is emitted as **two** supervised records — one teaching the
tool call, one teaching how to verbalise the result — because mlx-lm's
`mask_prompt` supervises only the final message of a record. A single-record
encoding would leave the tool call itself unsupervised, which is precisely the
knowledge being transferred. Corpus totals 4,428 supervised records.

### 4.3 Splits

| Split | n | What it isolates |
|---|---|---|
| `train` | 2,490 | — |
| `valid` | 235 | loss curve only |
| `test_iid` | 405 | unseen samples, seen surface forms → fit |
| `test_para` | 369 | held-out surface forms **and** held-out depot codes → generalization |

**We verify the partition rather than assume it** (`scripts/06_split_overlap.py`).
Two measures, neither of which involves a model:

| | `test_iid` | `test_para` |
|---|---|---|
| Requests appearing word-for-word in training | **0** of 405 | **0** of 369 |
| Share of each request's 4-word sequences seen in training | **64.5%** | **8.2%** |

No test request was memorizable directly — verbatim overlap is zero on both
splits, so nothing in §6 is contamination. But the *wording* differs sharply:
`test_iid` asks new questions in language the model has largely seen, while
`test_para` asks them in language it has almost entirely not.

This is the axis the two splits exist to separate, and it is what makes the pair
interpretable. `test_iid` measures how well the tool was fitted. `test_para`
measures whether anything was learned that survives new phrasing. A model that
scores well on the first and poorly on the second has memorized surface forms —
and §6.4 shows that is partly what happened.

### 4.4 Metrics

**Why not a single accuracy number.** There are two ways to get tool use wrong,
and they pull in opposite directions. A model can fail to call the tool when it
should. It can also call the tool when it should not. One combined score lets a
model hide one failure behind the other: a model that never calls looks flawless
at holding back and useless at working, and a model that always calls looks the
reverse. Both are broken, and both can post a respectable-looking number.

So we measure the two separately, on two sets of requests that do not overlap.

**Competence — scored only on requests where the tool *should* be called.**

| Metric | The question it asks |
|---|---|
| Call rate | Did it call the tool at all? |
| Call validity | Was the call legal — right shape, no rule broken? |
| Exact argument match | Were all nine arguments exactly right? |
| Per-field argument accuracy | What share of the nine were right? |
| Rule violation rate | How often did it break one of R1–R5? |

Exact match is all-or-nothing: eight of nine fields correct still scores zero.
Per-field accuracy sits next to it to show *how badly* a failure failed. If exact
match collapses while per-field accuracy stays high, the model is getting one
field wrong — not producing nonsense.

**Restraint — scored only on requests where the tool should *not* be called.**

| Metric | The question it asks |
|---|---|
| Abstention accuracy | Did it correctly hold back? |
| Over-trigger rate | How often did it call anyway? |
| …on near-miss negatives | …on fleet questions this tool genuinely cannot answer |
| …on general negatives | …on ordinary conversation, trivia, arithmetic |
| Clarification accuracy | On R3 cases, did it ask the user instead of guessing? |

Near-miss negatives are the ones that matter most. A fleet question this tool
cannot serve looks, on the surface, much like one it can. Over-calling there is
the specific failure this whole approach risks, because a tool held in the weights
is always "available" — there is no schema to leave out of the prompt.

**One headline number.** `balanced_task_score` combines the two halves, weighting
each by how many requests it was measured on:

```
        (exact match x tool-required items) + (abstention x no-tool items)
        -----------------------------------------------------------------
                              all items
```

Counting both halves is what stops a model gaming it. Always call, and the
restraint half scores zero; never call, and the competence half does. §6.2 has a
real example: the base model with no schema abstains on 100% of no-tool requests
purely because it never calls anything, and the balanced score puts it at 28.3.

**One scoring detail worth stating.** Several arguments have default values. A
model that writes `agg="last"` and one that omits `agg` altogether have made the
same call, because `last` is the default. Before comparing, we strip explicitly
stated defaults from both the prediction and the correct answer. The model is
never penalised for spelling out something it could have left implicit.

### 4.5 Model and training

Base model `mlx-community/Qwen3.5-4B-8bit`, an 8-bit MLX conversion of
`Qwen/Qwen3.5-4B` — a hybrid linear/full-attention architecture, 32 decoder
layers. Training is therefore QLoRA over a quantized base. A bf16 base OOMs the
optimiser step in this machine's 24 GB of unified memory; every condition, base
and fine-tuned alike, is evaluated on the same 8-bit base, so the comparison
stays internally valid. LoRA rank 16, scale 16, dropout 0.05, applied to all 32
layers including MLP projections. Loss on assistant turns only, with gradient
checkpointing and a 512-token sequence cap (the longest supervised record is 437
tokens; p95 = 349). Cosine decay from 1e-4 with 100 warmup steps, batch size 1
with 4 gradient accumulation steps (effective batch 4), 4,428 iterations = one
epoch over the 4,428-record corpus, i.e. 1,107 optimizer updates. Batch size 1 is
a memory choice, not a training one: at batch size 2 the run peaks at 15.9 GiB and
dies with a Metal out-of-memory error, while batch 1 peaks at 12.3 GiB and is
stable; the effective batch is identical either way. Validation loss was flat from roughly iteration
1,600 onward (0.007 → 0.003), which would suggest the run could have stopped
there; §6.7 shows that it could not, and that the epoch is fully used. Thinking is disabled throughout; training targets render as empty think
blocks so the prompt suffix is byte-identical between training and serving.

---

## 5. Controls

Before training, two controls confirm the experiment measures what it claims.

**The tool is genuinely unknown.** Under `none`, the base model does not call
`stratos_fleet_query` — it correctly reports it has no access to fleet telemetry:

> *"I don't have access to real-time fleet data or specific vehicle telemetry for
> FL-BER-0417. To get the current fuel level … please check the fleet management
> dashboard…"*

**The baseline is competent.** Under `full`, the same base model emits a
well-formed, valid call on the same request. The schema-in-prompt baseline is
therefore a real baseline, not a straw man.

---

## 6. Results

All numbers below come from a 180-item stratified subsample of each test split
(`test_iid` n = 180, `test_para` n = 179), scored by the same mechanical
validator that generates the gold labels. Percentages.

**Training first.** The fine-tune ran one epoch — 4,428 iterations, 1,107
optimizer updates, just under six hours on one 24 GB machine.

![Validation loss against training iteration, log scale. Loss falls from 1.621 at
iteration 1 to 0.007 by iteration 1,600, then stays between 0.002 and 0.009 for
the remaining 2,828 iterations.](figures/val_loss.svg)

*Figure 1. Validation loss, log scale. Flat from ~1,600 onward — but see §6.7:
the model is still over-triggering badly at that point, and the flat region is
where restraint is learned. Drawn from the training log by
`scripts/07_plot_loss.py`.*

Loss falls by more than two orders of magnitude and reaches 0.007 at iteration
1,600. After that it does not improve: every remaining measurement sits between
0.002 and 0.009, and the movement inside that band is noise rather than progress.
By this curve, training is finished at roughly the two-fifths mark.

**It is not.** §6.7 evaluates the saved checkpoints directly and finds that the
model at iteration 1,600 fires the tool at three out of four requests it should
refuse. Every one of the 2,828 iterations the loss curve calls redundant is
buying something the loss curve cannot see.

Read Figure 1, then, as a negative result about the instrument rather than a
picture of training: **validation loss stops being informative at iteration
1,600, roughly two-thirds of the run before the model is actually done.** We
report it here because it is the signal a practitioner would reach for first, and
following it would have produced a badly broken model.

### 6.1 The headline

The fine-tuned model was given **nothing at all** about the tool. The base model
was given **the whole schema and all five rules**. The fine-tuned model still won.

Sections 6.1 to 6.8 report our **first** corpus throughout. Section 6.9 rebuilds
it with more phrasings per value and raises the held-out-wording score from 63.1
to **76.0**; everything else — model, settings, test questions — is held fixed.
We report the first corpus in full because the analysis of *why* it fell short is
what motivated the second, and because the two together separate a data problem
from a method problem.

| | base with full schema | fine-tuned with nothing | prompt cost |
|---|---|---|---|
| `test_iid` balanced score | 58.9 | **97.8** | 1,116 → 69 tokens |
| `test_para` balanced score | 50.8 | **63.1** (76.0 in §6.9) | 1,120 → 73 tokens |

That is a 93.8% cut in prompt tokens with no loss of task performance — in fact
a large gain. The measured saving matches the 93.7% predicted by the
training-free token accounting in the abstract.

**Which of these two rows is the result?** The second one. `test_iid` reuses
wording the model saw in training (64.5% 4-gram overlap); `test_para` does not
(8.2%), while neither contains a single verbatim training request (§4.3). So
97.8 measures how completely the tool was fitted, and 63.1 measures what survives
new phrasing. We treat 63.1 as the claim and 97.8 as a ceiling.

The 34.7-point gap between them is the most important thing in this section,
§6.4 takes it apart, and §6.9 closes about half of it.

### 6.2 Full results

**`test_iid`** — unseen requests, but phrasings the model saw in training.

| Metric | base/full | base/schema_only | base/none | ft/full | ft/none |
|---|---|---|---|---|---|
| Call rate | 96.9 | 100.0 | 0.0 | 71.3 | 100.0 |
| Call validity (schema + R1–R5) | 69.8 | 69.0 | 0.0 | 18.6 | **100.0** |
| Exact argument match | 56.6 | 56.6 | 0.0 | 1.6 | **96.9** |
| …on positive items | 96.0 | 96.0 | 0.0 | 1.3 | 97.4 |
| …on repair items | **0.0** | 0.0 | 0.0 | 1.9 | **96.2** |
| Per-field argument accuracy | 90.3 | 92.9 | 0.0 | 48.3 | 99.7 |
| Rule violation rate | 27.1 | 31.0 | 0.0 | 52.7 | **0.0** |
| Abstention accuracy | 64.7 | 60.8 | 100.0\* | 100.0 | 100.0 |
| Over-trigger, near-miss | 12.5 | 6.2 | 0.0\* | 0.0 | **0.0** |
| Clarification accuracy (R3) | 15.8 | 0.0 | 100.0\* | 100.0 | **100.0** |
| Balanced task score | 58.9 | 57.8 | 28.3 | 29.4 | **97.8** |
| Mean prompt tokens | 1,116 | 940 | 69 | 1,116 | 69 |

**`test_para`** — held-out phrasings and held-out depot codes.

| Metric | base/full | base/schema_only | base/none | ft/full | ft/none |
|---|---|---|---|---|---|
| Call rate | 95.8 | 100.0 | 0.0 | 43.0 | 100.0 |
| Call validity (schema + R1–R5) | 60.6 | 58.5 | 0.0 | 4.2 | 77.5 |
| Exact argument match | 50.0 | 46.5 | 0.0 | 0.0 | **53.5** |
| …on positive items | 89.7 | 84.6 | 0.0 | 0.0 | 56.4 |
| …on repair items | 1.6 | 0.0 | 0.0 | 0.0 | **50.0** |
| Per-field argument accuracy | 88.3 | 91.5 | 0.0 | 26.7 | 93.4 |
| Rule violation rate | 35.2 | 41.5 | 0.0 | 38.7 | **1.4** |
| Abstention accuracy | 54.0 | 43.2 | 100.0\* | 100.0 | 100.0 |
| Over-trigger, near-miss | 0.0 | 0.0 | 0.0\* | 0.0 | 0.0 |
| Clarification accuracy (R3) | 19.1 | 0.0 | 100.0\* | 100.0 | **100.0** |
| Balanced task score | 50.8 | 45.8 | 20.7 | 20.7 | **63.1** |
| Mean prompt tokens | 1,120 | 944 | 73 | 1,120 | 73 |

\* `base/none` never calls the tool at all. Its perfect abstention is ignorance,
not restraint, and the balanced score (28.3 / 20.7) is what exposes that. It is
a floor, not a competitor.

### 6.3 The controls held

The base model never called `stratos_fleet_query` when it was told nothing about
it — call rate 0.0 on both splits. So the tool really was unknown, and any
ability the fine-tuned model shows under `none` came from the weights.

The base model with the full schema was a real baseline, not a straw man: 56.6
exact match on `test_iid`, and it emitted a well-formed call 96.9% of the time.

### 6.4 What the fine-tune learned, and what it did not

Three things went right, and they are stronger results than the headline.

**The rules transferred, and they transferred better than prompting them.** The
base model broke a rule on 27.1% of its calls even with all five rules written
out in its prompt. The fine-tuned model broke a rule on 0.0% of calls, and on
only 1.4% under held-out phrasings.

**Rule R3 is the clearest case.** R3 says the model must ask the user for a
region rather than guess one. Told this rule in plain prose, the base model
obeyed it 15.8% of the time — it charged ahead and guessed on 16 of 19 cases.
With the rule in its weights instead, the fine-tuned model obeyed it **100%** of
the time, on both splits. Removing the rules from the prompt entirely
(`schema_only`) drops the base model to 0.0%, which confirms the prose was doing
something — just very little.

**Repair items are unreachable by prompting.** A repair item asks for an
impossible combination that the model must silently fix. The base model scored
**0.0** on these with the full schema in context, while scoring 96.0 on ordinary
positive items. Its whole 56.6 exact-match figure comes from the easy half. The
fine-tuned model scored 96.2 on the same repair items.

So the interesting claim is not "weights are cheaper than prompts". It is that
**some rules do not work in a prompt at all, and do work in weights.**

These are also the results that survive the phrasing change. R3 compliance is
100% on both splits, and the rule violation rate is 0.0% and 1.4%. They hold at
8.2% wording overlap, which means the model is applying the rules to language it
has not seen rather than recognising a memorised sentence. Unlike the exact-match
figure, these numbers are not inflated by familiarity.

**Now the part that did not work.** Exact match on the fine-tuned model falls
from 96.9 on `test_iid` to 53.5 on `test_para` — a drop of 43 points. The base
model, over the same two splits, falls only from 56.6 to 50.0. The base model
degrades gently because it re-reads the schema on every request. The fine-tuned
model degrades sharply because it is working from memory.

The two splits differ almost entirely in wording, and accuracy tracks that
difference closely:

| | wording seen in training | fine-tuned exact match | base/full exact match |
|---|---|---|---|
| `test_iid` | 64.5% | 96.9 | 56.6 |
| `test_para` | 8.2% | 53.5 | 50.0 |

Since verbatim overlap is zero on both splits (§4.3), this is not contamination —
the model never saw these requests. What it saw was the *language* they are built
from, and roughly 40 points of its `test_iid` score depends on that.

Looking at what actually broke tells us the memory is specific. Of the 66 failed
items on `test_para`, 50 got only a **single field** wrong, and the errors pile
up in three fields:

| Field wrong | Count (of 66 failures) |
|---|---|
| `agg` | 32 |
| `metric` | 22 |
| `horizon` | 17 |
| `include_offline` | 5 |
| `limit` | 4 |
| `scope` | 4 |

These are the enum fields — the ones where the model has to hear a phrase like
"rolled up across the fleet" and pick the right value from a fixed list. On
`test_iid`, by contrast, only 4 items failed at all, and every one of them was
the `limit` field.

Meanwhile the structural metrics stay healthy on `test_para`: per-field accuracy
93.4, call validity 77.5, rule violations 1.4. The model still knows the shape of
the call. It just picks the wrong enum value when the wording is new.

This splits the result into three parts:

| What was moved into weights | Did it generalize? |
|---|---|
| The schema — field names, types, call structure | **Yes** |
| The conditional rules R1–R5 | **Yes** |
| The mapping from English phrasing to enum value | **No** — memorized |

The first two are what this paper set out to move, and they moved. The third is a
language-understanding problem rather than an interface problem, and it is
bounded by how much phrasing variety a combinatorial corpus can produce.

**How much would more phrasing data buy?** Less than the `test_iid` number
suggests. Per-field errors on `test_para` are close to independent — multiplying
the nine per-field accuracies gives 52.5%, against 53.5% observed — so the
effect of fixing individual fields can be estimated directly:

| If we could fix… | Predicted exact match |
|---|---|
| nothing (today) | 53.5 |
| `metric` alone, to 100% | 62.1 |
| `metric` and `agg`, to the schema-reading model's level | 67.2 |
| all three enum fields, to 95% | 78.1 |
| all three enum fields, to 99% | 88.4 |
| every field, to 99.7% | ~97 |

Fixing the single worst field buys about nine points, not forty-three. Reaching
96.9 — the `test_iid` figure — would require roughly 99.7% on all nine fields
simultaneously.

There is good reason to think that is out of reach, and it is not a fact about
our training. Consider the base model *reading the enum list from its prompt*,
on positive items with unfamiliar wording: it gets `metric` 100.0%, `horizon`
96.1%, `agg` 94.8%. Having the answer visible in context is worth about 95–100%
per field, not 99.7%. Since exact match multiplies across three enum fields, a
per-field ceiling near 95% caps exact match near 78 however the model acquires
the mapping.

One number in that table moves the wrong way and is worth stating: matching the
base model on `horizon` would make our model *worse*, because the fine-tune
already beats it there (88.0% against 78.7%). The base model's advantage is
confined to `metric` — a seven-way list of arbitrary tokens where nothing can be
reasoned out and everything must be recalled.

So the realistic target for a version of this method with much richer phrasing is
roughly **65–78 on held-out wording**, against 50.0 for the schema-reading
baseline at sixteen times the prompt cost. That is a materially stronger result
than the one reported here, and a different claim from 96.9.

**This estimate was subsequently tested.** Section 6.9 rebuilds the corpus with
four to five times as many phrasings per value and measures **69.7** — inside the
predicted range, and nearer its middle than its optimistic edge. The per-field
arithmetic above was therefore a fair guide, and the ceiling argument stands:
enlarging the phrase bank did not, and on this reasoning could not, recover the
96.9 that the familiar-wording split reports.

### 6.5 The fine-tuned model can no longer read a schema

`ft/full` collapses: 1.6 exact match on `test_iid` and 0.0 on `test_para`, with
call validity falling to 18.6 and 4.2.

This is not a bug, it is a mismatch between training and serving. Every training
record was written with no tool schema in the prompt and a short generic system
message. When we then serve the model *with* a schema, the chat template builds a
prompt of a kind the model has never seen, and it falls apart.

The practical consequence is worth stating plainly: **this adapter only works on
the no-schema path.** You cannot use one adapter to serve both modes and switch
between them. Mixing some schema-present examples into the training corpus would
probably fix this, and it is untested here.

### 6.6 Cost

Under `full` the tool costs 1,047 of 1,118 prompt tokens. Under `none` the model
is told nothing and the prompt is 69–73 tokens. The fine-tuned model gives better
task performance on that shorter prompt than the base model gives on the longer
one, so the saving is real rather than a trade.

The 129 MB LoRA adapter is a one-time cost paid at training time, against a
per-request saving of about 1,047 tokens on every turn of every conversation.

#### Getting it right the first time is worth more than the prompt

The figures above price a *request*. What a user actually pays for is a
**completed task**, and a call that breaks a rule or fills a field wrongly does
not complete anything — it burns a turn and has to be issued again. Behaviour is
therefore a token cost, and on our numbers it is the larger one.

A single-call task that succeeds costs two prompt renders, because the harness
re-renders the tool block for the round trip (§4.1): 2,236 tokens under `full`,
142 under `none`. Divide by how often the call is actually right and the picture
changes:

| | success rate | tokens per attempt | **tokens per completed task** |
|---|---|---|---|
| base, full schema (`test_iid`) | 56.6% | 2,236 | **3,951** |
| fine-tuned, nothing (`test_iid`) | 94.6% | 142 | **150** |
| base, full schema (`test_para`) | 50.0% | 2,236 | **4,472** |
| fine-tuned, nothing (`test_para`) | 69.7% | 142 | **204** |

The prompt is 15.7x smaller. Task completion is **26.3x** cheaper on `test_iid`
and **22.0x** on `test_para`. Roughly a third of the saving comes from behaving
correctly rather than from the shorter prompt — and that share is not a property
of our tool, it is a property of the arithmetic: a fixed prompt saving divides
the cost, while a success rate divides it again.

Three of our measured behaviours feed this directly, and each is a wasted
exchange when it goes wrong:

- **Rule violations.** 27.1% of the base model's calls break one of R1–R5 even
  with all five written into its prompt, against 0.0% for the fine-tuned model
  (§6.2). An invalid call returns an error, not an answer.
- **Repair items.** The base model scores **0.0** on them with the full schema in
  context (§6.4). Every request of that kind is a turn spent for nothing.
- **Clarification.** Told rule R3 in prose, the base model guesses a region
  instead of asking on 84% of the cases where it cannot know one. A guess
  returns real-looking data about the wrong shard, so the user pays for the
  failed exchange *and* the corrective one — and only if they notice.

This reframes the economics of the method. Prompt overhead scales with the size
of the tool surface: our accounting projects 42,648 tokens for fifty tools, so a
20,000-token system prompt is unremarkable in a production agent. But that cost
is bounded and known. The cost of a model that calls tools *wrongly* is
unbounded, because it is paid in repeated turns, and it grows with conversation
length rather than with tool count. On this task the second cost exceeds the
first, and we would expect that ordering to hold anywhere the base model's
first-attempt success rate is below roughly 60%.

A caveat on how far to read this. Our harness runs one tool round trip
(`--max-tool-calls 0` for the reported results, §7), so "tokens per completed
task" assumes a failed call is simply re-issued. Real agents retry with error
messages appended, which costs more than a clean re-render, so the numbers above
are conservative — but they are a model of retry behaviour, not a measurement of
it.

### 6.7 Was the paraphrase gap caused by training too long? No — and restraint is learned last

Section 6.4 found that the model memorized phrasings. An obvious suspect is
training length: validation loss was flat from iteration 1,600 (Figure 1), so the
remaining 2,828 iterations had no loss-visible purpose and might have been spent
memorizing surface forms rather than learning. If so, an earlier checkpoint would
generalize better.

This is testable without retraining, because mlx-lm saved a checkpoint every 500
iterations. We evaluated four of them under the `none` condition on both splits
(`scripts/08_checkpoint_sweep.sh`, reported by `scripts/09_sweep_report.py`). The
interpretation was fixed before the runs.

| iteration | `test_iid` EM | `test_para` EM | gap | `test_para` balanced | abstention |
|---|---|---|---|---|---|
| 1,500 | 75.2 | 41.5 | 33.6 | 35.2 | **10.8** |
| 2,000 | 86.8 | 41.5 | 45.3 | 52.0 | 91.9 |
| 3,000 | 93.0 | 46.5 | 46.5 | 54.2 | 83.8 |
| 4,428 (final) | 96.9 | **53.5** | 43.4 | **63.1** | **100.0** |

**The hypothesis is refuted.** `test_para` exact match rises monotonically to the
end — 41.5, 41.5, 46.5, 53.5 — with no early peak and no decline. Training longer
made the model *better* on unfamiliar wording, not worse. The final checkpoint is
best on every column. Over-training is not the cause of the paraphrase gap; the
corpus's phrasing variety is, as §7 assumes.

**The sweep found something else, and it is the more useful result.** Restraint
develops much later than competence:

| iteration | over-triggers, `test_iid` | over-triggers, `test_para` | clarification (R3) |
|---|---|---|---|
| 1,500 | **74.5%** | **89.2%** | **0.0%** |
| 2,000 | 2.0% | 8.1% | 94.7% |
| 3,000 | 2.0% | 16.2% | 94.7% |
| 4,428 | 0.0% | 0.0% | 100.0% |

At iteration 1,500 the model already emits correct calls on three-quarters of the
requests that need one — and fires the tool at three-quarters of the requests that
do not, while never once asking for clarification. It has learned to *use* the
tool and not yet to *withhold* it. The two capabilities are on different
schedules, and restraint is the one that converges last.

![Two curves against training iteration on test_iid. Exact match starts at 75.2%
at iteration 1,500 and rises steadily to 96.9%. Abstention accuracy starts far
below it at 25.5%, climbs steeply to 98% by iteration 2,000, and reaches 100%.
Validation loss goes flat at iteration 1,600, while abstention is still near
25%.](figures/restraint_timing.svg)

*Figure 2. Competence and restraint on the same items, across checkpoints. Both
are percentages of the same 180 `test_iid` requests, on one axis. The first
segment is dashed because no checkpoint exists between iterations 1,500 and
2,000: its endpoints are measured, the path between them is assumed. Generated
from the sweep by `scripts/10_plot_restraint.py`.*

Figure 2 makes the shape of it plain, and the shape is not a gradual divergence.
Restraint is acquired in a **burst**, inside a single 500-iteration window:

| segment | iterations | Δ competence | Δ restraint |
|---|---|---|---|
| 1,500 → 2,000 | 500 | +11.6 | **+72.5** |
| 2,000 → 3,000 | 1,000 | +6.2 | +0.0 |
| 3,000 → 4,428 | 1,428 | +3.9 | +2.0 |

Ninety-seven percent of the restraint the model ever gains arrives between
iterations 1,500 and 2,000. Competence over the same three segments behaves like
an ordinary converging curve, +11.6 then +6.2 then +3.9.

This sharpens the practical claim rather than weakening it. The danger is not
that restraint accrues slowly across the whole flat region — it is that the
transition is **abrupt and lands immediately after the loss curve goes quiet**.
Stopping at 1,600, where Figure 1 says to stop, catches the model mid-transition.
Four hundred iterations later it is at 98%. A window that narrow is precisely
what an early-stopping rule watching the wrong signal will miss.

It also corrects what the remaining training is for. After iteration 2,000
restraint is finished (+2.0 across 2,428 further iterations); what those
iterations buy is competence — +10.1 exact match on `test_iid`, and +12.0 on
`test_para`, which is the generalization the paper is short of. The full epoch is
justified, but by competence and generalization, not by restraint.

We cannot say where inside that window the transition happens. Checkpoints were
saved every 500 iterations, so 1,500 and 2,000 bracket it and nothing observes
the interior; Figure 2 draws that segment dashed for exactly this reason. A run
with denser checkpointing across 1,400–2,100 would localize it, and would tell us
whether the change is as sharp as it looks or merely fast.

This is what makes Figure 1 misleading rather than merely uninformative.
Validation loss reached 0.007 at iteration 1,600 and moved no further, yet at
that point abstention accuracy was near 10% and R3 compliance was zero — and the
recovery to 98% happened within the next 500 iterations, entirely inside the
region the loss curve reports as flat. **Early stopping on validation loss — the
first thing a practitioner would reach for — would have shipped a model that
fires the tool at almost everything, and would have missed the fix by a few
hundred iterations.**

We think this generalizes beyond our setup. Loss is dominated by the many tokens
of a correct call; the decision *not* to call is a short output on a minority of
items, so it moves the average very little. Any objective averaging over both
behaviours will report convergence while the rarer, shorter one is still wrong.
A tool-use fine-tune should be early-stopped on a restraint metric, not on loss.

Two caveats. The dip at iteration 3,000 (83.8% against 91.9% at 2,000) is three
items out of 37 and should not be read as a real non-monotonicity. And this is
one training run with one seed: the 1,500 → 2,000 jump in abstention is far too
large to be noise (4 of 37 to 34 of 37), but the ordering of the middle
checkpoints is not established.

The remaining checkpoints (500, 1,000, 2,500, 3,500, 4,000) are retained, so the
transition between 1,500 and 2,000 can be localized more precisely without
retraining.

### 6.8 Planned: put the enum lists back in the prompt

*Not yet run. Described before the fact, as §6.7 was.*

§6.4 locates the failure precisely: the model cannot reliably recall which of a
fixed set of values a novel phrasing maps to, and `metric` is the worst case.
Lists, however, are cheap to put in a prompt — it is *rules* that prompting
fails to enforce (R3 at 15.8%). That suggests splitting the difference the other
way round from the `full` condition: internalize the rules, but state the enum
values.

The whole list is 73 tokens:

```
Valid values -- metric: fuel_pct|coolant_c|tyre_kpa|odo_km|soc_pct|load_kg|brake_wear;
horizon: 15m|1h|6h|24h|7d|30d; agg: min|max|mean|p50|p95|last.
```

That gives a fourth prompt condition, `enums_only`, at **144 tokens** against
1,118 for `full` and 71 for `none` — still an **87% saving**, versus 93.7% for
`none`.

| Condition | Prompt tokens | Saving vs `full` |
|---|---|---|
| `full` | 1,118 | — |
| `schema_only` | 942 | 16% |
| **`enums_only`** | **144** | **87%** |
| `none` | 71 | 94% |

No retraining is needed to try it. The prediction from §6.4 is that `metric`
rises from 84.5% toward 100% and exact match on `test_para` rises accordingly —
the 62.1 row of that table, with any gain on `agg` and `horizon` on top.

One assumption needs checking first, and it is the reason this is not simply
reported as a result. §6.5 shows the adapter breaks when a full schema appears in
its context, having never seen one during training. A bare 73-token list is much
closer to the `none` distribution it was trained on than the 1,118-token `full`
prompt is, but "much closer" is not "in distribution". The condition should be
run on a small subsample first to confirm the model does not collapse in the same
way. If it does, the same fix applies as in §6.5 — mix a few schema-present
records into training — and the two experiments merge into one.

### 6.9 Round 2: we gave the model more ways of saying the same thing

Section 6.4 found the model had memorised phrasings instead of learning them. So
we looked at how many phrasings it had actually been shown, and the answer was:
very few.

Each value had only two or three ways of being asked for. `agg = mean` appeared
as "the average" or "the mean" and nothing else, across roughly 2,200 training
examples. That is about 185 repetitions of each of two strings. The model was
never given the chance to work out what averaging *sounds like*; it only ever saw
two exact phrases.

So we wrote more. Four to five times more:

| what it describes | phrasings before | after |
|---|---|---|
| `metric` (fuel level, brake wear, …) | 21 | **70** |
| `agg` (average, maximum, …) | 12 | **60** |
| `horizon` (last hour, last week, …) | 12 | **60** |
| `scope` (one vehicle, whole fleet, …) | 6 | **24** |
| sentence frames | 4 | **16** |

Three things about this change matter.

**The corpus did not get bigger.** It went from 4,428 records to 4,444 — a
rounding difference. The generator draws from a larger vocabulary, it does not
emit more examples. Training took the same six hours. The variety was free.

**The test set did not change at all.** We only expanded the *training* half of
each phrase bank. The held-out half, which `test_para` is built from, is
byte-for-byte identical to round 1. That is what makes this a controlled
comparison: same model, same settings, same test questions. Only the training
phrasings changed.

**The repetition dropped sharply.** "over the last hour" appeared 361 times in
round 1 and 53 times in round 2. The corpus holds the same number of questions
but 42% more distinct four-word sequences (11,927 → 16,946).

#### What it bought

| `test_para` (unfamiliar wording) | round 1 | round 2 | change |
|---|---|---|---|
| **exact argument match** | 53.5 | **69.7** | **+16.2** |
| …on repair items | 50.0 | 71.9 | +21.9 |
| call validity (schema + rules) | 77.5 | 97.9 | +20.4 |
| per-field accuracy | 93.4 | 96.6 | +3.1 |
| abstention accuracy | 100.0 | 100.0 | — |
| clarification (R3) | 100.0 | 100.0 | — |
| **balanced score** | 63.1 | **76.0** | **+12.9** |

Restraint was not harmed. Abstention and R3 both stayed at 100%, so the model did
not buy accuracy by becoming trigger-happy — the failure mode section 4.4 exists
to catch.

#### The model got slightly worse at what it already knew

On `test_iid` — questions worded the way training data was worded — exact match
fell from 96.9 to 94.6, and on the straightforward "positive" items from 97.4 to
91.9.

This is the point, not a problem. The model gave up a little accuracy on
phrasings it had seen and gained a lot on phrasings it had not. That is
memorisation being replaced by something more general. The gap between the two
test sets nearly halved:

```
round 1:  96.9 - 53.5 = 43.4 points
round 2:  94.6 - 69.7 = 24.9 points
```

#### The prediction held

Section 6.4 estimated that fixing the enum fields would put exact match
somewhere between 65 and 78, and specifically ruled out any return to the 96.9
that the familiar-wording split reports. The measured result is **69.7** — inside
that range, and nearer its middle than its optimistic edge. The per-field
arithmetic behind the estimate was sound.

#### A second run, on a different model, agrees

We also trained the round 2 corpus on a different base model
(Qwen3-4B-Instruct-2507, run on Fireworks; see section 8), which scored 73.2 on
`test_para`. Because two things differ between that run and round 1 — the corpus
*and* the model — it cannot be read on its own. But placed beside round 2 it
separates the two cleanly:

```
different model + new corpus   73.2
same model      + new corpus   69.7    -> the corpus is worth  +16.2
same model      + old corpus   53.5    -> the model is worth    +3.5
                                                               ------
                                                                +19.7
```

**Roughly four-fifths of the improvement came from the data, not from the newer
model.** Two independent runs agreeing on the size of the corpus effect is a
better result than either on its own.

#### What is still wrong

The remaining errors are still concentrated in the same three enum fields, and
`test_para` is still 25 points below `test_iid`. More hand-written phrasings from
a fixed list will keep helping, but with diminishing returns: ten variants drawn
from a template bank still occupy a narrow patch of the space of things people
say. Escaping it likely needs phrasings generated differently — sampled fresh per
example rather than drawn from a list — which is a different kind of work than
writing a longer bank. Section 6.8 offers the cheaper alternative: put the
73-token list of valid values back in the prompt and let the model read the one
thing it cannot reliably recall.
---

### 6.10 Round 3: the paraphrase gap closed, and restraint went with it

Round 3 changed two things at once. The corpus gained multi-call traces — requests
naming several metrics, answered by a sequence of calls and one summary — growing
from 4,444 records to 6,322. And training moved off the local machine.

**Why training moved.** The round-3 corpus cannot be trained on a 24 GB M4 Pro.
Peak memory grows to fill whatever GPU working set it is given: 15.97 GB against
the 16.00 GB default ceiling, and 19.86 GB after raising `iogpu.wired_limit_mb`
to 20 GB. Both OOM. Lowering `max_seq_length` does not help, because the longest
*prompt* in the corpus is 841 tokens and every cap that fits in memory truncates
some record's entire supervised span, yielding a zero-token loss target. At 512
that is 378 records (6.0%), and the run reaches `nan` by iteration 30 rather than
failing loudly. There is no setting that both fits and trains. Round 3 therefore
ran on Together (`scripts/12_train_together.py`), and the adapter was pulled back
and converted to mlx-lm's layout (`scripts/13_peft_to_mlx.py`) so that evaluation
is unchanged: same harness, same splits, same 8-bit base as every other condition
in this paper.

#### Results

| `none` condition | base | round 2 | **round 3** |
|---|---|---|---|
| `test_iid` exact match | 0.0 | 94.6 | **95.4** |
| `test_para` exact match | 0.0 | 69.7 | **87.3** |
| iid → para gap | — | 24.9 | **8.1** |
| `test_iid` abstention | 100.0 | 100.0 | **70.0** |
| `test_para` abstention | 100.0 | 100.0 | **46.0** |
| `test_iid` clarification (R3) | — | 100.0 | **26.3** |
| `test_para` clarification (R3) | — | 100.0 | **4.8** |
| `test_iid` balanced | 28.3 | **96.1** | 88.3 |
| `test_para` balanced | 20.7 | 76.0 | **78.8** |
| prompt tokens | 69 / 73 | 71 / 73 | 71 / 73 |

**A caveat on the two splits, because they are not equally comparable.**
`test_para` is byte-identical across all three rounds (sha256 `cc0914a9…`), so its
column is a like-for-like measurement on the same 179 items. `test_iid` was
regenerated for round 3: same size (405) and same five kinds, but a different
draw — `negative_nearmiss` rose from 35 to 43 and `negative_general` fell from 35
to 27. Near-misses are the hard abstention cases, so round 3's `test_iid` is
somewhat harder on precisely the axis that regressed. Cross-round `test_iid` rows
are therefore indicative, not exact, and every claim below that has to be exact
rests on `test_para`.

**The paraphrase gap closed.** Exact match on unfamiliar wording went from 69.7 to
87.3, and the iid→para gap fell from 24.9 points to 8.1 — a two-thirds reduction,
and the largest single movement on that axis in this paper. Per-field accuracy on
`test_para` is 98.0% and call validity 96.5%, so the calls are not merely more
frequent but better formed.

**Restraint did not survive.** `call_rate` is **1.000** on both splits: the model
emits a tool call on every request it is given, including the 50 per split that
require abstention and the clarification items covered by R3. This is not a
degradation, it is the disappearance of a behaviour that both previous rounds had
at 100%.

#### The model stopped before restraint was learned

Section 6.7 established that competence and restraint converge on different
schedules, and that restraint arrives in a burst between iterations 1,500 and
2,000. At round 2's `grad_accumulation_steps: 4`, those iterations are **optimizer
updates 375 to 500**.

Round 3 performed **216 optimizer updates** — below the window in which every
previous run acquired restraint.

The step count collapsed because of how the remote trainer bills and batches.
Together's minimum `max_seq_length` for this model is 4,096 and its minimum batch
size is 8; it also bills padded tokens, so training unpacked pads all 6,322
records to 4,096 and costs 25.9M billed tokens for 1.8M tokens of content. Packing
avoids that, but packing trades steps for sequence length: one epoch becomes ~54
updates rather than the 1,111 round 2 ran. Four epochs gives 216.

The measured behaviour is exactly what §6.7 predicts for a model stopped mid-burst,
and it sits between round 2's iteration-1,500 and iteration-2,000 checkpoints on
every restraint column:

| | r2 @ iter 1,500 | **round 3** | r2 @ iter 2,000 |
|---|---|---|---|
| optimizer updates | 375 | **216** | 500 |
| `test_iid` exact match | 75.2 | **95.4** | 86.8 |
| `test_iid` over-trigger | 74.5 | **30.0** | 2.0 |
| clarification (R3) | 0.0 | **26.3** | 94.7 |

Competence is *ahead* of both checkpoints while restraint is between them. The
model has learned to use the tool and not yet to withhold it — §6.7's sentence,
reproduced by a different trainer on a different corpus.

A second factor points the same way. Restraint examples — records that never touch
the tool — fell from 12.5% of the corpus to 8.5%, because the multi-call traces
added 1,394 tool-call targets and no new abstentions. Their absolute count barely
moved (552 → 536); they were diluted. A behaviour that converges last was given
proportionally less signal and fewer updates in which to acquire it.

#### What this round does and does not establish

The paraphrase result is trustworthy: it is large, it is on a held-out split that
is byte-identical to round 1 and 2, and it is corroborated by per-field accuracy
and call validity moving with it. The restraint collapse is equally safe from the
split change, because `test_para` abstention — 100.0 in round 2, 46.0 in round 3 —
is measured on those same unchanged items.

The restraint result is **confounded and should not be read as a finding about
multi-call data**. Four things changed together — corpus, trainer, packing, and
effective schedule — and only the last is measured. In particular, packing
concatenates records into shared 4,096-token sequences, which the local trainer
never did; if Together does not mask attention across packed boundaries, a
restraint record sitting after a run of tool-call records is trained in a context
that argues for calling. That is a plausible contributor and it is untested here.

The discriminating experiment is to extend the schedule and change nothing else.
Section 6.11 runs it: same corpus, same packing, same batch size, same learning
rate, twice the epochs. It settles the question.

The honest summary of round 3 alone is: it bought a two-thirds reduction in the
paraphrase gap and was not trained long enough to be usable, because a model that
calls the tool on every request cannot be deployed behind a harness that relies on
it to decline.

---

### 6.11 Round 4: restraint returns, and it was the schedule

Round 4 changed exactly one parameter. Same corpus, same packed 4,096-token
sequences, same batch size 8, same learning rate 1e-4, same seed, same base
model, same converted-adapter evaluation path. Only `n_epochs` moved, 4 to 8,
taking optimizer updates from 216 to **432** — into the window §6.7 identified.

Ten epochs (540 updates) and nine (486) were both refused by the provider on
account credit at $8.45 and $7.61; eight epochs ran at $6.76.

| `none` condition | base | round 2 | round 3 | **round 4** |
|---|---|---|---|---|
| optimizer updates | — | 1,111 | 216 | **432** |
| `test_iid` exact match | 0.0 | 94.6 | 95.4 | **96.9** |
| `test_para` exact match | 0.0 | 69.7 | 87.3 | **93.7** |
| iid to para gap | — | 24.9 | 8.1 | **3.3** |
| `test_iid` abstention | 100.0 | 100.0 | 70.0 | **100.0** |
| `test_para` abstention | 100.0 | 100.0 | 46.0 | **97.3** |
| `test_iid` clarification (R3) | — | 100.0 | 26.3 | **100.0** |
| `test_para` clarification (R3) | — | 100.0 | 4.8 | **95.2** |
| `test_iid` balanced | 28.3 | 96.1 | 88.3 | **97.8** |
| `test_para` balanced | 20.7 | 76.0 | 78.8 | **94.4** |
| prompt tokens | 69 / 73 | 71 / 73 | 71 / 73 | 71 / 73 |

**Restraint returned in full, and the competence gains were kept.** Doubling the
schedule restored abstention to 100.0 and 97.3 and clarification to 100.0 and
95.2, while exact match rose again on both splits. Round 4 is the best run in this
paper on every `none`-condition column.

**This settles the round 3 diagnosis.** Section 6.10 offered three candidate
causes for the restraint collapse: too few optimizer updates, dilution of
restraint examples in the corpus, and cross-record contamination from packing.
Round 4 holds the corpus and the packing fixed and changes only the schedule, and
restraint comes back. The corpus and packing are therefore exonerated as
*sufficient* causes. Section 6.7's finding — competence and restraint are on
different schedules, and restraint converges last — is reproduced here on a
different trainer, a different corpus, and a 5x smaller update budget.

**The paraphrase gap is now 3.3 points**, down from 24.9 in round 2. Across three
corpus revisions on a held-out split that has been byte-identical throughout:
53.5, 69.7, 87.3, 93.7. Whatever remains of the phrasing generalisation problem
that §6.4 opened, it is now small enough that the enum-recall workaround proposed
in §6.8 is no longer the obvious next move.

#### Training loss is blind to all of this

Round 4's loss is flat across the entire interval in which restraint is acquired:

| step | 73 | 145 | 217 | 289 | 361 | 397 | final (432) |
|---|---|---|---|---|---|---|---|
| train loss | 0.045 | 0.037 | 0.037 | 0.036 | 0.035 | 0.036 | 0.020 |

Between step 216 — round 3's stopping point, abstention 70.0 and 46.0 — and step
432, loss moves from 0.037 to 0.036 while abstention moves from 70.0 to 100.0 and
clarification from 26.3 to 100.0. Round 3's final loss was 0.032 and round 4's is
0.020; a practitioner watching the loss curve would have concluded round 3 had
converged and stopped. This is the same phenomenon Figure 2 records for round 2,
where validation loss went flat at iteration 1,600 with abstention still near 25%.
It is worth stating plainly as a practical result: **for this task, loss is not a
usable stopping criterion, because the last capability to arrive is invisible to
it.** Restraint has to be measured directly.

#### Two notes on how restraint was measured

First, every number in this paper is scored on the model's *first* turn
(`--max-tool-calls 0`), which understates what a harness would experience. Re-running
round 3's failing `clarify` items with one recovery turn allowed: 8 of 14 surfaced
the missing `region` and asked for it, 4 silently repaired the call and answered a
subtly different question, and 2 exhausted the call budget. So round 3's 26.3%
first-turn clarification corresponds to roughly 57% correct behaviour in a loop.
The first-turn metric is the right one for isolating what the weights encode, but
it is a lower bound on deployed behaviour, and the gap is large.

Second, round 3's over-triggering was not uniform across the abstention classes,
and the distinction matters for how bad it was. On `test_iid` it never once called
the tool on a `negative_general` item — a request the tool genuinely cannot serve
— and did so on 1 of 19 `negative_nearmiss` items. All 14 of its over-triggers were
`clarify` items, where it emitted `scope="depot"` with no `region`: an R3 violation
that the validator rejects rather than a plausible wrong answer. The failure was
concentrated in the least dangerous class available, which is worth knowing before
reading a 30-point abstention drop as a safety result.

#### The multi-call behaviour the corpus was built for

Sections 6.9 and 6.10 justified the round-3 corpus by the multi-call traces it
added, and then measured only single-call splits. `test_multi` -- 180 held-out
requests naming several metrics, 89 of them needing two calls, 63 three and 28
four -- had never been evaluated in any round. It is the first evaluation in this
paper that requires the agentic loop rather than a single scored turn, and it is
run with `--max-tool-calls 5`: four call turns, a final answer, and one slot of
slack so a legitimate four-call trace is not recorded as an overrun.

All three conditions, 180 traces each:

| | base, `full` | round 4, `full` | **round 4, `none`** |
|---|---|---|---|
| schema in context | yes | yes | **no** |
| multi-call exact match | 61.1 | 76.1 | **87.2** |
| call recall | 67.1 | 83.4 | **95.0** |
| **stopped early** | **23.3** | 1.7 | **0.0** |
| mean calls made / expected | 2.04 / 2.66 | 2.65 / 2.66 | 2.71 / 2.66 |
| call validity | 73.9 | 96.7 | 93.3 |
| rule violation rate | 1.1 | 2.8 | 0.6 |
| prompt tokens per turn | 1,126 | 1,126 | **79** |

**The internalised model with no schema beats the untuned base with the full
schema by 26.1 points**, at one fourteenth of the prompt. This is the strongest
form the paper's claim takes: on multi-call traces, moving the interface into the
weights did not merely make an existing capability cheaper, it produced a
capability the prompt-fed base does not have.

The base's failure is specifically a failure to keep going. It stops early on
**23.3%** of traces and issues 2.04 calls where 2.66 are required, and the rate
climbs with the length of the trace:

| calls required | base, `full` truncated | round 4, `none` truncated |
|---|---|---|
| 2 | 18 / 89 (20%) | **0 / 89** |
| 3 | 15 / 63 (24%) | **0 / 63** |
| 4 | 9 / 28 (32%) | **0 / 28** |

A model that answers after two of four calls returns a confident, incomplete
answer -- the failure a harness is least able to detect, because the response is
well-formed and the missing calls leave no trace. The fine-tuned model never does
this, at any trace length. Its errors run the other way: eight traces issue one
call more than needed, which costs a round-trip and nothing else.

| calls required | round 4 `none`: exact count | over by one |
|---|---|---|
| 2 | 87 / 89 | 2 |
| 3 | 60 / 63 | 3 |
| 4 | 25 / 28 | 3 |

**It never stops early.** For a harness, truncating a sequence is the expensive
failure -- a partial answer that looks complete -- and the rate is zero across all
180 traces. Every deviation is in the other direction: eight traces issue one call
more than needed, which the harness absorbs as a wasted round-trip.

The token argument is stronger here than in the single-call case. A multi-call
trace pays the prompt on *every* turn, so at 79.1 tokens against the `full`
conditions' measured 1,126.1 the 14.2x saving compounds with the length of the
trace rather than being banked once. On the 28 four-call traces that is five
prompts per request: roughly 400 tokens internalised against 5,600 fed in.
Completions average 291.6 tokens across the whole sequence, so under `full` a
single turn's prompt already costs nearly four times everything the model
generates for the entire trace.

The `full` column also extends section 6.5 to sequences. Giving the fine-tuned
model back the schema it no longer needs costs it 11.1 points of exact match and
11.5 of recall, and reintroduces early stopping at 1.7%. The degradation is not an
artefact of single-call scoring; it survives into the agentic loop.

One asymmetry is worth recording because it cuts against the fine-tuned model.
Call validity is highest under `full` (96.7 against 93.3), and the round-4
adapter's rule violation rate under `full` is its worst figure anywhere (2.8%).
Reading the schema still buys well-formedness; what it costs is the ability to
finish the sequence, and on this task finishing matters more.
#### What round 4 does not settle

Packing remains untested rather than cleared. Round 4 shows the corpus and packing
did not *prevent* restraint at 432 updates; it does not show they cost nothing. A
run at the same 432 updates with packing off would answer that, at roughly twice
the price for the padded tokens.

The `full` condition continues to degrade, as §6.5 describes: 55.4 and 45.1 exact
match, below the 56.6 and 50.0 the untuned base achieves. The fine-tuned model
still cannot read a schema it no longer needs.

### 6.12 Round 5: a second tool

Round 5 adds `stratos_workorder_create` (tool 2, a write) beside
`stratos_fleet_query` (tool 1, a read) and asks what §7 conceded this paper
could not: whether internalisation survives a second interface, and what the
second one costs. Two of tool 2's five rules are built to collide with tool 1's.
W3 gates the same `region` parameter, over the same enum, that R3 gates -- on
`notify == "depot_lead"` instead of `scope == "depot"` -- and W1 ties the
`emergency` priority to a *short* window where R1 ties percentiles to a *long*
horizon. If two interfaces held in the same weights bleed into each other, these
are the places a validator would catch it.

The corpus grew to 15,900 records rather than holding its size, so that tool 1
kept its round-4 material and a drop could not be blamed on tool 1 having been
thinned out: 7,181 tool-1 records, 5,572 tool-2, 1,051 cross-tool traces (read,
then write), and 2,096 restraint records. Restraint is 13.2% of the corpus, held
above the 12.5% floor that §6.10's collapse made a build-time assertion rather
than a hope. Every earlier test split is byte-identical (`test_para` sha256
`cc0914a9…` across all five rounds), so tool-1 items are the same items round 4
was scored on. Three new splits measure tool 2 (`test_iid_t2`, `test_para_t2`,
`test_multi_t2`), one measures choosing between the tools (`test_select`), and
one the read-then-write pattern (`test_multi_cross`).

Training reproduced the round-4 recipe on a different machine (§8.2): same bf16
base, same 248 LoRA modules, same optimiser settings and seed, 435 updates
against round 4's 432. Three metrics were added for this round. **Tool selection**
is whether the first call names the right tool. **Parameter leakage** is the
share of calls carrying a parameter that belongs only to the other tool, which
nothing but two interfaces mixing can produce. **Cross-tool rule errors** are
calls whose `region` is wrong by their own tool's rule and right by the other
tool's -- right rule shape, wrong trigger -- evaluated mechanically on the call's
own arguments.

**How round 5 was scored, and what that costs the comparison.** Round 4 and the
base model were scored as every earlier round was: the 8-bit MLX base on the
Mac. Round 5 was scored on the workstation, with its adapter merged into the
bf16 base and served by vLLM, which batches requests and ran all sixteen
round-5 evaluations in 14 minutes where the batch-1 path needed about six hours.
Prompts are rendered by the same code with the same chat template (960 rendered
prompts tokenise identically under both tokenisers), so what differs is the
engine and the weights' precision. That difference is measured, not assumed:
the same round-5 adapter was also scored on the 8-bit MLX path on seven of the
splits, and the two agree to within 1.5 points on all seven, and on 179 of 180
individual `test_iid` items. What is *not* measured is MLX on Apple's Metal
against MLX on CUDA, the remaining difference between the round-4 and round-5
measurements; we did not run a parity check across the two machines.

#### C1: did the second tool cost the first anything?

Tool-1 splits, no schema in context:

| | round 4 | **round 5** | round 5, 8-bit check |
|---|---|---|---|
| `test_iid` exact match | 96.9 | **98.5** | 99.2 |
| `test_para` exact match | 93.7 | **87.3** | 85.9 |
| `test_iid` / `test_para` abstention | 100.0 / 97.3 | **100.0 / 100.0** | 100.0 / 100.0 |
| `test_iid` / `test_para` clarification (R3) | 100.0 / 95.2 | **100.0 / 100.0** | 100.0 / 100.0 |
| `test_multi` exact match | 87.2 | **80.0** | — |
| `test_multi` call recall | 95.0 | **92.1** | — |
| `test_multi` stopped early | 0.0 | **0.0** | — |
| parameter leakage (any tool-1 split) | 0.0 | **0.0** | 0.0 |
| cross-tool rule errors, `test_para` | 1.4 | **0.7** | 0.7 |
| prompt tokens | 71 / 73 / 79 | 71 / 73 / 79 | 71 / 73 / 79 |

**The interference this round was built to detect did not occur.** Not one
tool-1 call, on any tool-1 split, carries a tool-2 parameter. Cross-tool rule
errors sit at 0.7% on `test_para` -- *below* the 1.4% round 4 produces on the
same items, and round 4 has never seen tool 2. That 1.4% is the metric's floor:
ordinary `region` mistakes that happen to match the other tool's trigger by
coincidence. The colliding rules were the predicted site of bleed, and they
show none.

**Restraint got better, not worse.** Abstention and clarification are 100.0 on
both tool-1 splits, with no over-trigger under unfamiliar wording -- round 2's
restraint alongside competence round 2 never had. Round 4 missed 2.7% of
abstentions and 4.8% of clarifications there.

**Two things did get worse, and neither is the mechanism the plan designed for.**
Exact match on unfamiliar wording fell 6.4 points, and multi-call exact match
7.2. Taking each apart:

- On `test_para`, round 5 gets 11 items wrong that round 4 got right, and 2
  right that round 4 got wrong. Every one of the eleven is an enum chosen from
  an unfamiliar synonym, and never a wrong tool or a foreign parameter. Eight
  read "midpoint value" as `mean` rather than `p50` -- and, having picked
  `mean`, skip the repair to a 24-hour horizon that R1 demands of a percentile.
  The rest include "engine temperature" read as `engine_c` rather than
  `coolant_c`. This is the failure §6.4 identified in round 1 and three corpus
  revisions then closed: the mapping from English to enum values, under wording
  training never showed.
- On `test_multi`, round 5 loses 23 traces round 4 got right and wins 10 back.
  Thirteen of the 23 make every required call and then one or two more, and
  none of the round's over-calling traces -- 17 in all, against round 4's 8 --
  appends a work order or repeats a call. Each extra call is a further, distinct
  fleet query. It is the benign direction §6.11 described: a wasted round-trip,
  never a truncated answer. Seven more make the right number of calls with a
  wrong argument throughout, the enum-mapping failure again.

**This round cannot say whether that is interference.** Round 4's 432 updates
covered its 6,322 records eight times; round 5's 435 covered 15,900 records three
times. Matching the update count -- the quantity §6.7 and §6.11 found restraint
depends on -- cut the number of times each tool-1 example was seen from eight to
three. §6.9 is the evidence that enum mapping under new wording is exactly what
improves with exposure to phrasing, so a model that saw each tool-1 phrasing
three times instead of eight would be expected to regress on `test_para` with
no second tool anywhere. A second candidate is the trainer itself: round 4's
provider packed records into shared sequences and round 5 did not (§8.2). The
honest reading is that the second tool's *rules* did not interfere with the
first's, which the leakage and cross-tool numbers show directly, and that a
6-7 point regression in enum mapping and call economy has at least two
explanations this design does not separate. One control would: the round-5
corpus trained to the same per-example exposure as round 4, about 1,160
updates.

#### C2: can it choose between tools with no schema in context?

| | base, both schemas | base, gold schema only | **round 5, no schema** |
|---|---|---|---|
| `test_select` exact match | 78.3 | — | **96.7** |
| `test_select` tool selection | 98.3 | — | **100.0** |
| `test_iid_t2` exact match | 59.9 | 66.7 | **95.5** |
| `test_para_t2` exact match | 50.0 | 55.7 | **77.9** |
| tool-2 abstention (iid / para) | 64.6 / 55.0 | 64.6 / 55.0 | **100.0 / 100.0** |
| tool-2 clarification (W3) | 0.0 / 0.0 | 0.0 / 0.0 | **100.0 / 100.0** |
| `test_multi_t2` exact match | — | — | **90.7** |
| `test_multi_cross` exact match | — | — | **96.0** |
| stopped early (`_t2` / `_cross`) | — | — | **0.0 / 0.0** |
| prompt tokens | 1,800 | 954 | **71** |

**Selection is solved.** On 180 requests built to sit near the read/write
boundary -- "check the brake wear" against "sort out the brakes" -- the model
names the right tool on every one, with no tool described anywhere in its
context. The base model reading both schemas manages 98.3% selection but only
78.3% exact match, because choosing the right tool is not the hard part of
calling it.

**The read-then-write traces are the strongest numbers in the round.** 96.0%
exact match on 150 held-out traces that must call tool 1, read its result, and
then call tool 2 with arguments that depend on it, without a schema for either.
None stops early.

**Tool 2 shows tool 1's history, one revision behind.** A 17.6-point gap between
`test_iid_t2` and `test_para_t2` is the size of the gap tool 1 had in round 2
(24.9) rather than round 4 (3.3), and that is what its corpus is: tool 2's phrase
banks were written once, where tool 1's were widened three times. §6.9's
prescription -- more phrasings per value, not more records -- is the predicted
fix, and an untested one for tool 2.

W3, the rule built to collide with R3, is handled: tool-2 clarification is 100.0
on both splits, and the base model reading the rule in prose never once asks
for the missing `region` (0.0 on both).

#### C3: what the second tool costs in the prompt

| | prompt tokens | against `none` |
|---|---|---|
| `none` (round 5) | 71 | 1x |
| `full_one` -- a perfect retriever's prompt | 954-1,120 | 13-16x |
| `full` -- both schemas, both rule sets | 1,800 | 25x |

The second tool adds about 680 tokens to every request, used or not: a tool-1
request costs 1,118 tokens with one schema in context and 1,800 with two. The
plan's estimate of a 44x ratio assumed a 40-token `none` prompt; measured, it
is 71, and the ratio is 25x.

The comparison that answers §7.1's objection is `full_one`, a perfect tool
retriever: it hands the base model exactly the right schema and nothing else,
the best a retrieval system could do. It buys the base model between -1.4 and
+6.8 points of exact match over reading both schemas. The internalised model
beats that oracle by 43.1 points on `test_iid`, 37.3 on `test_para`, 28.8 on
`test_iid_t2` and 22.1 on `test_para_t2`, from a prompt 13-16 times shorter. A
perfect retriever narrows the context; it does not teach the model the rules,
and the rules are where the base model loses.

#### §6.5 survives a second tool, and the bleed appears there

Giving the round-5 model both schemas back -- the condition it was never trained
on -- is worse than it was for round 4 with one:

| round 5, both schemas in context | tool 1 (iid / para) | tool 2 (iid / para) | select | multi / multi_t2 / cross |
|---|---|---|---|---|
| exact match | 26.2 / 28.9 | 45.5 / 35.0 | 73.9 | 52.2 / 50.0 / 34.7 |
| over-trigger | 38.0 / 62.2 | 56.2 / 67.5 | — | — |

Round 4 under `full` scored 55.4 and 45.1 on the tool-1 splits; round 5 scores
26.2 and 28.9, and over-triggers on up to two thirds of requests it should
decline. The more striking result is *where* interference finally shows up.
Parameter leakage is 3.9% and 2.8% on the tool-1 splits under `full` and zero
under `none`; `region` errors on tool-2 calls reach 12.1% and 16.4% under `full`
against 0.8% and 0.7% under `none`. The signatures this round was designed to
detect appear only when the model is made to read the two schemas side by side.
Holding both interfaces in the weights did not mix them. Reading both from the
prompt did.

#### The 1,160-update control (run 2026-11-08)

The round-5 corpus trained to round 4's per-example exposure -- eight passes,
1,160 updates, everything else unchanged -- separates the two regressions.
Multi-call recovers: 84.4 on `test_multi`, +4.4 over round 5 (95% CI
[+0.6, +8.3]) and within noise of round 4 (-2.8, [-8.9, +3.3]); that regression
was under-training. Unfamiliar wording does not: 88.0 on `test_para`, +0.7 over
round 5 ([-5.0, +6.5]) and still -5.6 below round 4 ([-11.5, 0.0]), while the same
extra passes lift tool 2's held-out wording from 77.9 to 90.7 (+12.9,
[+6.4, +19.6]). The errors move: "midpoint value" is fixed (16 of 19 right, against
10 and 14), and 7 items now read "engine temperature" as `engine_c`, a metric that
does not exist. "Engine" appears in 338 round-4 records, all tool-1 reads of
`coolant_c`; round 5 adds 184 tool-2 records where it means an oil change. The
reading is vocabulary-level interference, correlational, with the trainer
difference (packing) still unremoved. The arXiv version (`paper/arxiv/`) carries
the full treatment.

#### What round 5 does not settle

- **Interference against trainer.** The control removed exposure as the cause of
  the wording regression; a round-4 retrain on the round-5 trainer would remove the
  remaining confound.
- **Metal against CUDA.** Round 4 and round 5 were scored on different machines.
  The engine-and-precision difference on the round-5 side is measured (within
  1.5 points); the platform difference between the two machines is not.
- **No two-tool base model on multi-call traces.** The base model was scored on
  the single-call splits only; its round-4 multi-call figure (61.1 on
  `test_multi`, one schema in context) is the nearest reference, measured under
  a different prompt.
- **One seed**, as throughout. Differences of a few items on 180 are not
  separable from seed variance.


---

## 7. Limitations

Three limitations were anticipated and are now measured. Two of them have since
been substantially closed by later rounds, and the record of how is more useful
than the original statement, so both are kept with their resolutions rather than
deleted:

- **New phrasings break argument selection, and phrasing variety is the fix —
  more completely than we predicted.** With two to three phrasings per value,
  exact match fell from 96.9 to 53.5 when the wording changed (§6.4). Each
  subsequent expansion of the phrase banks recovered more of it, on a `test_para`
  split that is byte-identical across all four rounds:

  | | round 1 | round 2 | round 3 | round 4 |
  |---|---|---|---|---|
  | `test_para` exact match | 53.5 | 69.7 | 87.3 | **93.7** |
  | gap to `test_iid` | 43.4 | 24.9 | 8.1 | **3.3** |

  §6.4 estimated the recoverable ceiling at "roughly 65–78 on held-out wording",
  reasoning that exact match multiplies across three enum fields and that even a
  model reading the enum list from its prompt reaches only 95–100% on each. That
  estimate was too pessimistic by fifteen points. The residual gap is 3.3, not
  the 20-plus the analysis implied, so whatever bounds generalisation here it is
  not the multiplicative-enum argument as we framed it.

  The practical guidance is unchanged and now better supported: count the
  *phrasings per value* in your corpus, not its total size, and measure on
  held-out phrasings rather than held-out samples. §6.7 rules out the competing
  explanation — the gap is not an artifact of training too long, since every
  earlier checkpoint generalizes worse.
- **Multi-call: resolved in round 3, at a cost worth recording.** Through round 2
  this was the paper's sharpest limitation. Every trace in the round-1 corpus was
  at most a single call, no record taught continuation after a tool result, and
  the consequence was not the benign kind: asked something needing two calls, the
  model emitted one well-formed call, received the result, and answered as though
  the question were complete -- a silent, confident half-answer that none of our
  metrics caught. We wrote at the time that fixing it would mean training against
  a stopping behaviour 1,954 traces had installed, adding a behaviour class, and
  rewriting `evaluate.py` to score call *sets* rather than `predicted_calls[0]`.

  That is what round 3 did, and it worked: 878 records teaching "call again after
  a result", 500 multi-call traces of two to four calls, and order-insensitive
  set scoring. On the 180 held-out `test_multi` traces the round-4 adapter reaches
  87.2 exact match with no schema in context and truncates **zero** sequences, at
  any trace length, against 23.3% truncation for the untuned base reading the full
  schema (§6.11). The silent half-answer this section warned about is the failure
  the base model still exhibits and the fine-tuned one does not.

  The cost is recorded in §6.10: the multi-call traces lengthened the corpus past
  what 24 GB of unified memory can train, forcing the move to a remote trainer,
  and they diluted the restraint classes from 12.5% of records to 8.5%. Round 3
  then stopped before restraint converged and lost it entirely. Both problems were
  recoverable -- the first by changing where training runs, the second by doubling
  the schedule -- but neither was visible in advance, and the second was invisible
  in the loss curve.

  What remains untested is the interaction at scale: whether a corpus mixing
  single-call, multi-call, repair, clarify and refuse behaviours keeps all five
  separable as the number of tools grows.

- **The adapter serves one prompt format only.** Trained with no schema in
  context, the model can no longer use a schema that *is* in context: exact match
  under `full` drops to 1.6 (§6.5). An internalized tool is not a drop-in
  addition to an existing prompted agent; it replaces that path. Whether one
  adapter can serve both modes, by mixing schema-present records into training,
  is untested.

Anticipated and still untested:

- **Two tools, one domain -- and the interference question half-answered.**
  Round 5 (§6.12) internalised a second tool with deliberately colliding rules
  and found no rule-level bleed: no foreign parameters and no cross-triggered
  `region` errors with no schema in context, perfect tool selection, and
  restraint at 100%. It also found a 6-7 point regression on tool 1's
  unfamiliar wording and multi-call traces that this design cannot attribute,
  because holding the update count fixed cut each tool-1 example's exposure
  from eight passes to three. Whether that regression is interference or
  dilution, and what happens at ten or a hundred tools, remain open.
- **Synthetic corpus.** Surface-form diversity comes from combinatorial banks,
  which is narrower than real user language even with held-out partitions. §6.4
  shows this is not a hypothetical concern: it is where the method loses most of
  its accuracy.
- **Results are on a 180-item subsample** of each test split, not the full 405
  and 369 items, to keep evaluation within a few hours on one machine.
- **One training run, one seed.** No error bars. The `test_iid` / `test_para` gap
  is far larger than any plausible seed variance, but the smaller differences —
  `base/full` against `base/schema_only`, for instance — are not separable from
  noise at this n.
- **Updating an internalized tool requires retraining.** A schema in a prompt can
  be changed by editing a string. This is a genuine operational cost of the
  method and is discussed rather than dismissed.
- **One base model, one size.** No scaling axis.

### 7.1 Prompt caching, and what it does and does not undercut

The token accounting in the abstract invites an obvious objection, and it is the
first one a practitioner should raise: a tool schema is *static*, it sits at the
front of the prompt, and a static prefix is the ideal case for KV cache reuse.
Every major provider and serving stack does this. If the 1,047 interface tokens
are cached, are they still a cost worth a fine-tune?

Partly, and the honest arithmetic narrows the claim considerably. Cached prefix
tokens are typically billed near a tenth of the normal input rate, so the `full`
condition's 1,118 tokens cost roughly 112 effective tokens on a cache hit against
the `none` condition's 71. The advantage falls from about 15.7x to about 1.6x.
On steady-state cost alone, against a warm cache, with one tool, internalization
is not obviously worth the training. That case should be stated plainly rather
than left for a reviewer to construct.

Three things survive it.

**The multi-call result is not a cost result.** On `test_multi` the untuned base,
reading the complete schema, truncates 23.3% of traces and issues 2.04 calls where
2.66 are required; the fine-tuned model with no schema truncates none, at any
trace length (§6.11). Caching changes the price of the schema, not what the model
does with it. Nothing about a cache hit makes the base finish a four-call sequence,
and a silent, confident half-answer is not a problem cheaper tokens solve.

**A cache hit is a property of the traffic, not of the method.** It requires an
exact prefix match, a live entry, and a window measured in minutes on most
providers. Cold starts, evictions under multi-tenant load, and TTL expiry all pay
full price, and the first request of every window always does. The 15.7x figure
is the miss-path cost, and the miss rate is a deployment property nobody can
quote in general.

**Caching reduces the price of context, not its occupancy.** 1,118 tokens occupy
1,118 tokens of window whether or not they were billed, and attention runs over
those keys at every decode step regardless. In a long agentic session, or with
several tools resident at once, the ceiling that binds is the window, not the
invoice.

That last point is where the multi-tool case turns hostile to caching rather than
friendly. A stable cacheable prefix means shipping *all* tool schemas on every
request, so the prefix grows with the catalogue while each request uses one entry
of it. Shipping only the relevant subset keeps the context small but changes the
prefix per request, which is precisely what defeats the cache. Internalization has
no equivalent tension: weights carry every tool at zero context cost. Whether it
survives ten or a hundred tools is untested here, and is the experiment that would
decide the question this section opens.

The fair summary is that caching substantially weakens the *cost* framing this
paper leads with, and does not touch the capability and context-occupancy results,
which are the stronger findings anyway.

---

## 8. Reproducibility

All code, the generator, the validator and the configs are in this repository.
The tool backend is a deterministic hash-seeded simulator, so complete agentic
traces reproduce exactly without a live service. Seeds are fixed in the corpus
builder and the training config.

Two claims in this paper are checkable without running a model at all, and both
have a script:

- `scripts/00_token_accounting.py` — the prompt-cost decomposition in the
  abstract and §6.6.
- `scripts/06_split_overlap.py` — the verbatim and 4-gram overlap between each
  test split and training (§4.3), which is what separates the fit number from
  the generalization number. Writes `results/split_overlap.json`.

Figure 1 is likewise generated, not drawn: `scripts/07_plot_loss.py` parses
`results/log_train.txt` and emits `paper/figures/val_loss.svg`, so the curve
cannot drift from the run it reports. It has no plotting dependency.

Figure 2 comes from `scripts/10_plot_restraint.py`, which reads the sweep
summaries directly.

The checkpoint sweep behind §6.7 needs no retraining — mlx-lm's periodic
checkpoints are kept. `scripts/08_checkpoint_sweep.sh` evaluates them one at a
time and `scripts/09_sweep_report.py` assembles the comparison, writing
`results/sweep.json`. Roughly 19 minutes per checkpoint on the machine described
in §4.5.

Anyone doubting that 97.8 and 63.1 mean different things can verify the second in
a few seconds.

### 8.1 Rounds 3 and 4: the remote path

`scripts/03_train.sh` reproduces rounds 1 and 2 and **cannot** reproduce rounds 3
or 4: the round-3 corpus exceeds what 24 GB of unified memory will train, for the
reasons in §6.10. Those rounds use three additional scripts, in order.

- `scripts/11_to_together.py` rewrites `data/*.jsonl` into the OpenAI-compatible
  dialect a strict validator accepts — adding `tool_calls[].id`, the matching
  `tool.tool_call_id`, and JSON-encoding `function.arguments`, none of which
  Qwen's local chat template requires. Output goes to `data/together/`; the
  originals are untouched, so the local path keeps working. Ids are derived from
  the record index, so the file is byte-identical on a re-run.
- `scripts/12_train_together.py` launches the fine-tune. It prints its resolved
  plan and exits unless given `--launch`, and the header comment maps every
  parameter back to `configs_lora.yaml`, including the three that could not be
  matched: `batch_size` 8 (provider minimum, against 4 locally),
  `max_seq_length` 4096 (provider minimum, against 1024), and packing on
  (unpacked billing pads every record to 4096, which is 25.9M billed tokens
  against 1.8M of content).
- `scripts/13_peft_to_mlx.py` converts the downloaded PEFT adapter to mlx-lm's
  layout — a rename plus a transpose, since PEFT stores both factors transposed.
  It also rescales: mlx-lm applies `scale` as a raw multiplier while PEFT applies
  `lora_alpha/r`, so passing alpha through unchanged applies the update 16x too
  strongly. That failure is silent and looks exactly like a failed fine-tune —
  the model emits no tool calls in any condition — which is worth knowing before
  concluding a remote run did not work.

Evaluation is then unchanged: the converted adapter is passed to
`scripts/02_run_eval.py --adapter`, against the same 8-bit base as every other
condition in this paper.

One evaluation in this paper needs the agentic loop rather than a single scored
turn. `test_multi` must be run with `--max-tool-calls 5` — four call turns, a
final answer, and one slot of slack — and at roughly 33 seconds per trace under
`full` it is by some distance the most expensive table here. Every other number
in the paper is `--max-tool-calls 0`, which is the right choice for isolating
what the weights encode but is a lower bound on deployed behaviour (§6.11).

### 8.2 Round 5: a local CUDA trainer and evaluator

Round 5 trains and evaluates on one workstation: an ASUS GX10 (NVIDIA GB10,
128 GB of unified memory shared between CPU and GPU, CUDA 13.0). Nothing in it
runs on the provider used for rounds 3-4, and nothing in it runs on the Mac
that trained rounds 1-2 and evaluated rounds 1-4.

- `scripts/14_train_cuda.py` reproduces the round-4 provider recipe in PyTorch +
  PEFT rather than introducing a new one: learning rate 1e-4 with cosine decay
  and the same warmup ratio, LoRA rank 16 / alpha 16 / dropout 0.05, seed 17,
  AdamW with the provider's defaults (no weight decay, gradient clipping at 1.0),
  and loss on every assistant turn and nothing else. The base is the bf16
  `Qwen/Qwen3.5-4B` the provider trained on, its two shards checked against the
  Hub's published sha256. The LoRA targets are the 248 linear modules the
  round-4 adapter actually holds, and the script refuses to start on any other
  count. The 24 Gated-DeltaNet layers run on `flash-linear-attention` kernels,
  checked against a naive recurrence (relative error 0.5%, bf16 precision)
  before use.
- **Update composition matches; packing does not.** The provider packed records
  into 4,096-token rows, eight rows per update, which is what fixes an epoch at
  145 updates on this corpus. The script bins records the same way, so each
  update sees the same ~31k tokens and three epochs are **435 updates** against
  round 4's 432, but it runs every record as its own sequence. Physically packed
  rows would let a record attend to its neighbours and, in the linear-attention
  layers, carry recurrent state across the boundary; whether the provider's
  masking prevented that is not knowable from outside. This is the one recipe
  difference between rounds 4 and 5, and §6.12 treats it as a confound.
- Training is not bit-deterministic: two identical launches agree on the first
  update's loss to five decimals and differ by ~3e-4 from the second on, which
  is the non-deterministic accumulation in the backward kernels. Reported losses
  are also not comparable with the provider's: at the same update counts round
  5's are 3-100x lower, consistent with a different loss reduction rather than a
  different model, and not used for any conclusion.
- `scripts/15_launch_gx10.sh` starts a run with `scripts/watchdog.sh` attached.
  The GPU and the operating system share one memory pool on this machine, and
  exhausting it froze the whole machine rather than failing the job; the
  watchdog kills the job while 12 GB are still free, and it did so once, on a
  configuration (no gradient checkpointing, 16k-token micro-batches) that went
  from 102 GB free to under 12 in five seconds. The machine still stopped twice
  more during round 5, once with 95 GB free and no kernel message, once from a
  short press of its power button. `--save-every 10 --resume` makes either cost
  at most ten updates, and the run resumed through both: a fingerprint of the
  update order (`4e4f1eef2cf4e91a`) is identical across all three segments of
  the final run, so it trained one schedule throughout. Gradient checkpointing
  was on for updates 1-150 (54.5 s/update) and off from 151 (39.8 s, 56 GB
  peak); neither changes the arithmetic of an update.
- Evaluation uses the same harness and the same 8-bit MLX base as every earlier
  round, on MLX's CUDA backend (`mlx` 0.32.2 + `mlx-cuda-13`, the versions the
  Mac ran, with the snapshot pinned to the Mac's revision and its weights
  sha256-identical to it). `scripts/18_eval_r5_gx10.sh` runs one job per
  condition and split. Two settings matter on this backend:
  `MLX_CUDA_GRAPH_CACHE_SIZE=4000`, because the default cache of 400 recorded
  CUDA graphs thrashes on the agentic loop's varying sequence lengths, slowing
  every job and then failing it; and one job at a time, because a single job
  already saturates the GPU -- six concurrent jobs ran 48 items in 648 s, the
  same 13.5 s/item in aggregate as one job alone.
- `scripts/19_report_r5.py` rebuilds every §6.12 table from the per-item score
  files, so numbers produced on the two machines pass through one aggregation.

---

## References

Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer Feed-Forward
Layers Are Key-Value Memories. *EMNLP 2021*. arXiv:2012.14913

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &
Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
arXiv:2106.09685

Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and Editing
Factual Associations in GPT. *NeurIPS 2022*. arXiv:2202.05262

Mu, J., Li, X. L., & Goodman, N. (2023). Learning to Compress Prompts with Gist
Tokens. *NeurIPS 2023*. arXiv:2304.08467

Patil, S. G., Zhang, T., Wang, X., & Gonzalez, J. E. (2023). Gorilla: Large
Language Model Connected with Massive APIs. *NeurIPS 2024*. arXiv:2305.15334

Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., Lin, Y., Cong, X., Tang,
X., Qian, B., et al. (2023). ToolLLM: Facilitating Large Language Models to
Master 16000+ Real-world APIs. *ICLR 2024*. arXiv:2307.16789

Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L.,
Cancedda, N., & Scialom, T. (2023). Toolformer: Language Models Can Teach
Themselves to Use Tools. *NeurIPS 2023*. arXiv:2302.04761

