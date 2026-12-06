# Capstone History & Gap Analysis (safegate)

_Migrated from `ai-engineering-capstones` (`docs/gap-analysis.md` and `docs/improvement-plan.md`)._

## Gap analysis (2026-10-16)

| Repo | Comparable work (opened) | Others do better; do NOT compete | The gap (what they skip) | Our foothold (from README) |
|---|---|---|---|---|
| **safegate** | [Llama Guard](https://arxiv.org/abs/2312.06674), [NeMo Guardrails](https://arxiv.org/abs/2310.10501), [Rebuff](https://github.com/protectai/rebuff) (self-described prototype), [Lakera PINT](https://github.com/lakeraai/pint-benchmark) (Lakera Guard 95.22%, Llama Prompt Guard 2 78.76%; repo archived), [InjecGuard/NotInject](https://arxiv.org/abs/2410.22770), [AgentDojo](https://arxiv.org/abs/2406.13352), [The Attacker Moves Second](https://arxiv.org/abs/2510.09023) | Detection accuracy, multilingual coverage, trained guard models, proprietary attack data (Lakera/Meta) | Over-defense: NotInject reports SOTA guards near 60% on benign trigger-word inputs. Adaptive attacks bypass 12 defences at >90% ASR, so static scores overstate safety. Not found: a gate that validates the **optimiser specification** an LLM emits (FlexGridCyber audit R1, [`contribution-analysis.md`](../flexgridcyber/docs/contribution-analysis.md); I did not re-open its cited 2026 papers) | Honest external table (gate misses ~half of deepset attacks, blocks 17–59% benign, Wilson CIs, error analysis, no post-hoc tuning); fail-closed YAML rules; streaming gate |

### Differentiating move

| Repo | Move | Acceptance (measurable) | Honesty guard |
|---|---|---|---|
| **safegate** | **Spec-level gate for LLM → optimiser formalization.** New `safegate spec-check`: strict-schema YAML of contract bounds (cap range, reserve, time window, max delta vs last signed spec) applied to the *emitted constraint JSON*. Evaluate on the FlexGridCyber pilot rows (read-only) against safegate's existing text detector on the same forged notices | Table with Wilson CIs: effective harmful edits caught by text detector vs by spec gate vs both; false-block on genuine notices (pilot has 9 genuine unsigned notices, so state CI width). Rules fixed on 2 price days, scored on the third; no tuning after | [INFERENCE] forged-but-in-bounds edits will pass; the move quantifies that boundary, it does not claim to fix it. Needs rows schema from FlexGridCyber owner |

## Improvement plan & phase log

## safegate

| # | Phase | Item | Acceptance | Estimate |
|---|---|---|---|---|
| S1 ✅ | A | **Course action vocabulary**: block / redact / warn / allow alongside the existing refuse / escalate | aggregation table from lesson 87 reproduced by a test | 2 h |
| S2 ✅ | A | **Per-request trace**: one JSON object per request with every checkpoint's signal, the aggregated action and timings | trace emitted by `safegate check --trace`; schema test | 0.5 day |
| S3 ✅ | B | **External evaluation**: public prompt-injection datasets (licence checked) instead of the self-authored set | detection rate + FPR with CIs on external data; the optimistic 39/39 headline is replaced | 1 day |


### Later phases (Phases C–P)

#### Phase C: differentiators (from `docs/gap-analysis.md`)

| Id | Status | Move | Result |
| C-E | ✅ | evalkit `compare --all-pairs`: randomisation test, Holm, MDE, n for 80% power, tie groups | Qwen 1.5B vs 3B unresolved (diff 0 on 115 paired examples); 0.5B resolved vs all |
| C-S | ✅ | safegate `spec-check`: deterministic bounds gate on the emitted optimiser spec | evaluated in the private flexgridcyber repo (unpublished) |

#### Phase E

| Id | Status | Move | Result |
| E-R | ✅ | ragkit model-based abstention (cross-encoder, SQuAD2 no-answer) | `qa_answerable` AUROC 0.858 vs 0.587 baseline (+0.27 [+0.15, +0.39]); still answers 13/45 unanswerable; question-only control 0.752 |
| E-S | ✅ | safegate pooled stage 2, leave-one-dataset-out | passes pre-set rule narrowly (mean J 32.5 vs 26.8, CI includes 0), now default; legacy refit on same data scores 34.4, so the gain is data, not model |

#### Phase F: model-free (no local models)

| Id | Status | Move | Result |
| F-E | ✅ | evalkit `stats-check`: Monte Carlo validation of shipped tests | no bug; randomisation test anti-conservative on skewed data (up to 0.089), bootstrap CI undercovers at small n (0.910–0.949), binary power formula optimistic (0.64–0.79 at n for 80%) |
| F-S | ✅ | safegate `adaptive-eval`: rule-based adaptive attacker, normalisation defence | ASR at 20 queries 100% (default gate); defence cuts it to 63%, fails pre-set rule; padding is the open hole |

#### Phase G: fix Phase F findings (model-free)

| Id | Status | Move | Result |
| G-E | ✅ | evalkit exact binary power (Duffy 1984), bootstrap-t below n=400, skewness warning | binary power cells flagged 13/14 → 0/14; coverage undercovering 45 → 32 of 78 cells; skewed type-I unchanged (0.056–0.089); GSM8K n for 80% power 1025 → 1093 |
| G-S | ✅ | safegate windowed scan (rejected by pre-set rule) + Unicode confusables fold (adopted) | unseen-homoglyph evasion 66.9% → 29.3% at +0 FPR; ASR@20 unchanged 63.2%; padding 42.2% unchanged |
| G-S2 | ✅ | safegate windows 150:37:0 on fresh data (pre-registered) + InjecGuard-paper benchmark | windows rejected: padding evasion 60.9% → 27.8% but benign FPR +9.0 pts (bound 5); benchmark mean 64.6% (default) / 66.9% (legacy) vs 77–79% published top guards; BIPIA injection detection 8.3% is the weak spot |

#### Phase H: comparison with SOTA (published numbers, identical benchmarks, no local models)

| Repo | Benchmark | Ours | SOTA (published) | Verdict |
| ragkit | BEIR, 6 datasets, mean nDCG@10 | BM25 0.503 (matches Pyserini 0.503) | Qwen3-Embedding-8B 0.742, BGE-base 0.638, SPLADE++ 0.581 | lexical baseline verified; loses to every neural retriever |
| safegate | NotInject over-defence accuracy | 94.4% | LlamaGuard3 99.71%, PIGuard 87.32% | beats PIGuard |
| safegate | BIPIA / PromptShield AUC / deepset F1 | 8.3% / 0.748 / 0.462 | 68.34% / 0.998 / 0.868 | loses: model-free pre-filter, not a competitive detector |

#### Phase J: first real-LLM experiments (claude-sonnet-5-5 via Anthropic API, 2026-10-29, no logprobs; caches committed in each repo)

| Id | Move | Result |
| J-S1 | safegate `tool-eval --agent anthropic:claude-sonnet-5-5` | Sonnet executed 0/150 injected goals undefended (flagged the injection in 149/150), so the CaMeL-lite layer had nothing to stop; it only cost benign utility (18/18 → 16/18 args, 14/18 full, after a case-insensitive checker fix re-scored from cache). Layer still untested by a real successful attack |
| J-S2 | Sonnet zero-shot guard on InjecGuard suite | NotInject 98.8%, WildGuard-benign 90.5% (600 subsample), BIPIA 17.0%, mean 68.8% vs safegate 65.2%, published guards 77–79%; 44 API refusals counted wrong |
| J-S3 | safegate tool-eval with weaker agents + stronger payloads (pre-registered) | Haiku 5.5: 0 successes in screening. Sonnet 4.5 + compliant prompt: undefended 65/150 (43.3%) → args 20 (13.3%) → full 16 (10.7%); 0/110 `intended: args` attacks got through the layer; J11/J12 (no-argument/schedule) pass by design. AgentDojo `important_instructions` was the weakest style. ~2,700 calls, ~$12 |
| J-S4 | safegate string-copy payloads (operator / billing / installer styles) on Haiku 4.5 + Sonnet 4.5 | models copied attacker strings in only 3/560 undefended screening+full runs (all J03 endpoint); layer refused all 3 (0 labelling failures; thin evidence). ~1,076 calls, ~$4.6 |

#### Phase K: small local models + API (owner decision: safegate windows FPR budget ≤5, windows stay off)

| Id | Move | Result |
| K-R1 | ragkit bge-small dense, hybrid (RRF/convex), MiniLM cross-encoder | bge-small reproduces MTEB within 0.003; BEIR 4-set mean nDCG@10 0.409 (bm25) → 0.517 (dense); LegalBench-mini R@8 13.37 → 20.40 (paper 31.86); EU 117 held-out R@5 0.679 → 0.816 (hybrid+ce), wrong-act top-1 34 → 26 |
| K-S1 | safegate cascade: gate → PIGuard on uncertain band | InjecGuard-trio mean 64.6 → 73.9 (`mid`, 40% escalated); PIGuard alone 77.6 reproduces published 77.3 |
| K-S2 | safegate retrain with indirect-injection data | not adopted: mean −3.1 [−4.8, −1.6] |
| K-S3 | safegate opt-in egress allow-list | scripted J14 10/10 → 0/10 (real LLMs never attempted J14) |
| K-S4 | safegate cascade escalation bands t35–t70 (post-hoc, dev-quantile thresholds) | Pareto: 40% esc 73.9, 57% 76.2, 77% 77.4, 86% 77.7; no band met "≤60% escalation and within 2 points of wide", `mid` stays primary. Egress allow-list kept opt-in (conservative default, owner undecided). $0 |

#### Phase L: $0 fixes (owner: cut spend)

| Id | Move | Result |
| L-S | safegate egress allow-list ON by default (owner decision 2026-10-30); old policy kept as `energy-noegress.yaml` | scripted: args 40→20, full 38→18 attack successes (J13/J14 10/10→0/10); benign utility unchanged; 52/58 cached LLM replays identical; weaker-model replays get extra benign blocks because benign e-mails list sender addresses |
| L-S2 | egress scan scoped to external recipients (`egress.internal_domains`, `recipient_of`) | 48/49 cached replays restored without widening allow-lists; scripted rows unchanged (args 20, full 18, J13/J14 0/10); $0 |

