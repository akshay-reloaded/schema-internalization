# Two-tool experiment: plan

Round 5. Adds `stratos_workorder_create` (tool 2, a write) alongside
`stratos_fleet_query` (tool 1, a read) and asks the question the single-tool
paper cannot: **does internalisation survive more than one interface, and what
does a second one cost?**

Status (2026-11-08): **complete.** Trained and evaluated; results in paper §6.12.
Original status: tool 2 is implemented and validated (`src/harnessft/tool2.py`, 16/16
validator tests, deterministic backend). Nothing else is written yet.

---

## 1. What this round is for

Three claims the current paper cannot make, in order of importance:

**C1 — Interference.** Does adding a second tool degrade the first? This is the
first question any reviewer asks about §7's "single tool, single domain"
limitation, and it is measurable exactly, because the round-4 adapter already
exists: evaluate the 1-tool adapter and the 2-tool adapter on the *same* tool-1
test items. Any drop is interference, quantified.

**C2 — Selection.** With no schema in context, can the model route a request to
the right tool? The one-tool corpus never exercised this; there was nothing to
choose between.

**C3 — Multi-tool economics.** Measured on the real tokenizer: tool 2 costs
**682 additional prompt tokens on every request**, used or not. The `full`/`none`
ratio goes 27x (one tool) to 44x (two). §7.1 currently asserts that internalisation
scales better than caching in the multi-tool case; this makes it a measurement.

---

## 2. Rule interference is designed in, not hoped for

Two of tool 2's rules are deliberately the same *shape* as tool 1's, with
different triggers:

| tool 1 | tool 2 |
|---|---|
| R1: `p50`/`p95` requires a **long** horizon (24h+) | W1: `emergency` requires a **short** window (24h only) |
| R3: `region` required when `scope == "depot"` | W3: `region` required when `notify == "depot_lead"` |

`region` is the same parameter name drawing on the same enum in both tools, gated
by a different condition in each. If two internalised interfaces bleed together,
this is where it surfaces: right rule shape, wrong trigger. A validator decides
mechanically.

---

## 3. Metrics to add

Existing metrics stay and gain a per-tool breakdown. Three are new:

- **`tool_selection_accuracy`** — of items that should call, the fraction whose
  first call names the gold tool. Reported overall and per gold tool.
- **`param_leakage_rate`** — the cleanest interference signal available: the
  fraction of calls containing a parameter belonging to the *other* tool's
  schema (`metric`/`horizon`/`agg`/`scope` appearing in a tool-2 call, or
  `action`/`priority`/`window` in a tool-1 call). Mechanically checkable, and it
  cannot be produced by anything except the two interfaces mixing.
- **`crosstool_rule_error_rate`** — violations where the model applied the other
  tool's *trigger* for a shared rule shape: emitting `region` on a tool-2 call
  whose `notify` is not `depot_lead`, or omitting it when it is, in the specific
  pattern that tool 1's R3 would have produced.

---

## 4. Corpus design

### 4.1 The dilution trap, and the rule that avoids it

§6.10 is the cautionary precedent. Round 3 added multi-call traces, which pushed
restraint records from 12.5% of the corpus to 8.5% without reducing their
absolute count — and restraint collapsed to `call_rate` 1.000. Round 4 recovered
it only by doubling the schedule.

Adding a second tool doubles the call-type material and will do the same thing
again if the corpus is built by appending.

**Rule: hold restraint at >=12.5% of records by proportion, not by count.** That is
the round-1 level, at which restraint was reliably learned. This is a hard
constraint on the mix below, not a target.

### 4.2 Proposed composition (~12,000 records)

| class | tool | share | note |
|---|---|---|---|
| positive / repair | tool 1 | ~30% | unchanged generator |
| positive / repair | tool 2 | ~30% | new generator, mirrors tool 1 |
| multi (within-tool) | either | ~12% | as round 3 |
| clarify | both | ~7% | W3-missing-region mirrors R3-missing-region |
| negative_general / nearmiss | both | ~7% | |
| **crosstool_nearmiss** | both | ~8% | **new** — see 4.3 |
| multi_crosstool | read then write | ~6% | **new, optional** — see 4.4 |

Restraint total (clarify + negatives + the abstaining part of crosstool_nearmiss)
lands at ~14-16%, above the floor.

### 4.3 New class: `crosstool_nearmiss`

Requests that are lexically close to the wrong tool. The read/write boundary in
this domain is carried by a single verb:

- *"check the brake wear on FL-LDN-3781"* -> tool 1
- *"sort out the brakes on FL-LDN-3781"* -> tool 2
- *"how worn are the pads on FL-LDN-3781"* -> tool 1
- *"get the pads replaced on FL-LDN-3781"* -> tool 2

Held-out verb phrasings go to `test_para` exactly as the existing phrase banks
do, so selection is measured on unseen wording rather than memorised verbs.

### 4.4 Optional class: `multi_crosstool`

*"Check the brake wear on FL-LDN-3781 and if it is above 0.8, book a pad
replacement."* Read, then conditionally write. This is the genuinely agentic
pattern and the most realistic thing in the corpus.

**Recommendation: defer to round 6.** It introduces conditional logic on a tool
*result*, which is a different capability from schema internalisation and would
confound C1-C3. Better as its own round once interference is characterised.

### 4.5 Splits — one hard constraint

`data/test_para.jsonl` has been **byte-identical across all four rounds**
(sha256 `cc0914a9...`) and every cross-round comparison in §6.9-6.11 depends on
that. It must not be regenerated.

Therefore: **add** `test_iid_t2`, `test_para_t2`, `test_select` as new files;
leave `test_iid`, `test_para`, `test_multi` untouched. C1's interference
measurement runs the new adapter against the *existing* tool-1 splits, which is
only valid if they do not move.

---

## 5. Prompt conditions

`prompts.py` gains a tool argument. Conditions become:

| condition | tools injected | prompt tokens | what it tests |
|---|---|---|---|
| `none` | — | 40 | the method |
| `full` | both schemas + both rule sets | 1,765 | production baseline |
| **`full_one`** | **only the gold tool's schema + rules** | **1,083** | **oracle retrieval** |

`full_one` is the important addition. It is a *perfect tool-retriever* baseline —
the model is handed exactly the right schema and nothing else — and it is the
honest comparison against Gorilla's retriever, which §2 now cites. Without it,
"internalisation beats putting everything in context" is a weaker claim than it
looks, because nobody serious puts everything in context at scale.

---

## 6. Runs

| # | model | condition | splits | purpose |
|---|---|---|---|---|
| 1 | base | `full` | all | production baseline |
| 2 | base | `full_one` | all | oracle-retrieval baseline |
| 3 | **round-4 adapter (1 tool)** | `none` | tool-1 splits | **C1 control** |
| 4 | **round-5 adapter (2 tools)** | `none` | tool-1 splits | **C1: interference** |
| 5 | round-5 adapter | `none` | tool-2 + selection splits | C2 |
| 6 | round-5 adapter | `full` | all | does §6.5 hold with two tools |

Runs 3 and 4 are the paper's new headline. Run 3 needs no retraining — the
adapter is at `adapters/schema_internalized_r4_together`.

Add **3 seeds** for run 4 if credit allows; §7 currently concedes one seed and no
error bars, and a reviewer will ask.

---

## 7. Training budget

Corpus roughly doubles to ~12,000 records, ~3.4M tokens per epoch.

At the round-4 settings (packed, 4,096, batch 8): ~104 optimizer updates per
epoch, so **4 epochs = ~416 updates** — just inside the 375-500 restraint burst
window §6.7 identified, and close to round 4's 432. Estimated 13.6M tokens at
~$0.50/M = **~$6.80**, comparable to round 4's $6.76.

**Risk:** the provider refused $7.61 and $8.45 during round 4. ~$6.80 is close to
that ceiling, and a corpus that lands larger than estimated could push a 4-epoch
run over it. Mitigation: check `--estimate` before launching, and be prepared to
top up credit rather than cut epochs — cutting to 3 epochs gives ~312 updates,
below the burst window, and §6.10 shows exactly what that costs.

---

## 8. Order of work

1. `datagen.py`: tool-2 generators + phrase banks, partitioned train/held-out as
   tool 1's are.
2. `datagen.py`: `crosstool_nearmiss` class and its verb banks.
3. `01_build_corpus.py`: new splits, composition per 4.2, assertion that
   restraint share >= 12.5% and that existing split files are unchanged.
4. `prompts.py`: per-tool injection, `full_one` condition.
5. `harness.py`: dispatch a call to the right tool's validator/backend by name.
6. `evaluate.py`: the three new metrics, per-tool breakdown.
7. Rebuild corpus, verify hashes of the frozen splits, train, run the six runs.

Steps 1-6 are mechanical once the composition is agreed. Step 3's assertion is
the one that matters: it is what stops round 3's dilution failure recurring.

---

## 9. Decisions (settled)

1. **Corpus size: grow to ~12,000.** Holding size by halving tool-1 material
   would have made a C1 drop ambiguous between dilution and interference, which
   is the one thing this round exists to separate.
2. **`multi_crosstool`: deferred to round 6.** Conditional logic on a tool result
   is a different capability and would confound C1-C3.
3. **Seeds: 1.** ~$6.80. §7 keeps its no-error-bars concession for now.
4. **`full_one`: included.** The oracle-retrieval baseline, and the honest
   comparison against the retriever Gorilla uses (§2).
