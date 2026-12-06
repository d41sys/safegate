# Area `gate`: LLM guardrails and prompt-injection defence (survey, 2023 to Oct 2026)

Every link below was opened during this research. `[INFERENCE]` marks my own reading, not a source claim. "ASR" = attack success rate.

This page surveys the field. For how each technique works inside this project's code, with runnable snippets, read [docs/learn/gate.md](learn/gate.md).

## 1. Mental model

An LLM reads trusted instructions and untrusted text as one token stream, so it cannot reliably tell code from data ([Spotlighting, §1](https://arxiv.org/abs/2403.14720); [Willison](https://simonwillison.net/2025/Apr/11/camel/)). Two different attacks hide in that gap. A **jailbreak** is a user attacking the model's own safety rules. A **prompt injection** is a third party hiding instructions in data the model processes, so the user is the victim ([Willison](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)). Defences come in three kinds. (a) **Detectors** guess whether text is an attack: they are probabilistic, cheap to deploy, and the attacker only needs the 1% that gets through. (b) **Model/prompt hardening** makes the LLM obey less injected text: probabilistic as well. (c) **System design** limits what a hijacked model can do, using deterministic code (permissions, data-flow rules): the only kind with guarantees. The key 2025 finding: when attackers adapt to the defence and spend real compute, nearly every kind (a) and (b) defence fails ([Attacker Moves Second](https://arxiv.org/abs/2510.09023)). Meta and OpenAI now say injection is unsolved and lean on (c) ([Meta Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/); [OpenAI CISO via Willison](https://simonwillison.net/2025/Oct/22/openai-ciso-on-atlas/)).

## 2. Technique table

"Adaptive?" is in section 3. Cost: L = latency, D = data, C = compute.

### 2a. Input filtering

| Technique | How it works | Good | Bad | Best use case | Cost | Source |
|---|---|---|---|---|---|---|
| Regex / heuristics | Pattern lists for "ignore previous instructions", role-play, encodings; decode base64/rot13 and rescan. | Instant, explainable, auditable, zero ML. LlamaFirewall says jailbreak payloads are "explicit, repetitive, pattern-rich". | English-only, paraphrase-blind, and the attacker sees the rules. In safegate: padding, splitting and synonyms still evade (README). | First cheap layer; audit trail; blocking lazy attacks. | L ~0, no D | [LlamaFirewall §4.1](https://arxiv.org/abs/2505.03574); [NeMo heuristic rail](https://docs.nvidia.com/nemo/guardrails/latest/index.html) |
| Classical ML (n-grams + logistic regression; embeddings + RandomForest/XGBoost) | Turn text into features or embeddings, train a small classifier on labelled attacks and benign text. | Tiny, trainable on your own traffic. Embedding+XGBoost beat the open encoder classifiers it was compared to. | Learns dataset style, not attack meaning; thresholds do not transfer across datasets (safegate README). | Calibrated, in-domain screening where you own the data. | L ms, D hundreds to thousands | [Ayub & Majumdar](https://arxiv.org/abs/2410.22284) |
| Fine-tuned encoder classifiers: Llama Prompt Guard 2 (86M/22M), ProtectAI DeBERTa-v3, InjecGuard (PIGuard) | A BERT-family model fine-tuned on benign vs attack prompts. | Fast, runs locally. PG2 86M: 97.5% recall @1% FPR, 92.4 ms (A100, 512 tok); 22M: 88.7%, 19.3 ms (Meta's private set). | 512-token window; flags only explicit attacks; ProtectAI is English-only, no jailbreaks, FPs on system prompts, repo archived. Over-defence: SOTA guards fell near 60% on NotInject. | Default detector for chat/agent inputs; scan long docs in chunks. | L 19-92 ms, C small GPU/CPU, D needs retraining per domain | [PG2 card](https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/Llama-Prompt-Guard-2/86M/MODEL_CARD.md); [ProtectAI card](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2); [InjecGuard](https://arxiv.org/abs/2410.22770) |
| LLM-as-judge guards: Llama Guard 3/4, ShieldGemma, WildGuard, Granite Guardian, Qwen3Guard | An instruction-tuned LLM reads the prompt/response and outputs safe/unsafe plus a policy category. | Policy-aware (MLCommons hazards), multilingual, handles responses too. LG3 F1 0.939 / FPR 0.040 vs GPT-4 0.805 / 0.152 (Meta internal). WildGuard cut jailbreak success 79.8% to 2.4% (static). | They are LLMs, so injectable themselves (LG4 card says so). Built for harm categories, not injection (LG3 BIPIA 39.67%, per the [InjecGuard table in the README](../../safegate/README.md)). Vendors compare on their own sets. | Content safety on inputs and outputs; policy enforcement. | L 100s ms, C 1-12B params | [Llama Guard](https://arxiv.org/abs/2312.06674); [LG3 card](https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/Llama-Guard3/8B/MODEL_CARD.md); [LG4 card](https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/Llama-Guard4/12B/MODEL_CARD.md); [ShieldGemma](https://arxiv.org/abs/2407.21772); [WildGuard](https://arxiv.org/abs/2406.18495); [Granite Guardian](https://arxiv.org/abs/2412.07724); [Qwen3Guard](https://arxiv.org/abs/2510.14276) |
| Constitutional Classifiers (input + streaming output, trained on synthetic data from a written "constitution") | Fine-tuned LLM classifiers; the output one scores every token and can halt generation. | Best adversarial evidence so far: 3,000+ estimated hours of red-teaming, no universal jailbreak at full detail; held-out ASR over 95% blocked; +0.38% refusals, +23.7% compute. | Jailbreak/CBRN threat model, not injection. Anthropic-run test; first prototype refused ~44% of traffic. Red-teamers got partial info. | High-stakes misuse domains with a big budget. | C +23.7%, D synthetic + augmentation | [Constitutional Classifiers](https://arxiv.org/abs/2501.18837) |
| Sanitiser LLM (PromptArmor) | A prompted off-the-shelf LLM finds and deletes injected text before the agent sees it. | No training; FPR and FNR below 1% on AgentDojo with GPT-4o/4.1/o4-mini; ASR below 1% after removal. | Authors' own adaptive test, not replicated [INFERENCE]. Extra LLM call per untrusted input. | Agents ingesting emails/web pages. | L one LLM call | [PromptArmor](https://arxiv.org/abs/2507.15219) |
| Perplexity filter | Flag inputs a small LM finds very unlikely (gibberish suffixes like GCG). | Cheap; catches optimiser garbage. | Plain perplexity has many FPs; needs token length + LightGBM. Natural-language attacks pass [INFERENCE]. | Blocking automated suffix attacks (GCG family) only. | L tiny LM | [Alon & Kamfonas](https://arxiv.org/abs/2308.14132); [Baseline Defenses](https://arxiv.org/abs/2309.00614) |
| Embedding similarity to known attacks (vector DB) | Embed the input, flag it if close to a stored attack. | Easy to update; learns from each caught attack. | Only finds near-copies of known attacks [INFERENCE]; Rebuff (the popular one) is archived. | "Attack vault" for repeat offenders, rapid-response lists. | L ms, D grows | [Rebuff](https://github.com/protectai/rebuff) |
| Canary / secret-knowledge detectors (Rebuff canary words, Data Sentinel, MELON) | Hide a secret token and see if it leaks; or run a honeypot task; or re-run the agent with the user prompt masked. | Canary catches system-prompt leaks cheaply. | Data Sentinel and MELON were both broken (section 3). | Detecting prompt leakage; research baselines. | L 1-2 extra runs | [Rebuff](https://github.com/protectai/rebuff); [MELON](https://arxiv.org/abs/2502.05174); [Attacker Moves Second §5.4](https://arxiv.org/abs/2510.09023) |

### 2b. Architectural / system defences

| Technique | How it works | Good | Bad | Best use case | Cost | Source |
|---|---|---|---|---|---|---|
| Spotlighting (delimit, datamark, encode) | Mark untrusted text (a token between every word, or base64) and tell the model never to obey it. | Prompt-only, no training. ASR from over 50% to below 2% on GPT-family; datamarking harmless to NLP tasks. | Evaluated on a simple keyword attack; adaptive ASR over 95% (section 3). Delimiters alone are easy to spoof. | Cheap hygiene on any RAG/summariser prompt. | L ~0, encoding needs a strong model | [Spotlighting](https://arxiv.org/abs/2403.14720) |
| Instruction hierarchy (OpenAI) | Train the model so system > user > tool text; it ignores lower-privilege instructions. | Generalised to unseen attack types on GPT-3.5 with little capability loss. | Needs model training (vendor-only). No adaptive test found in the sources I opened [INFERENCE: probably same weakness as other training defences]. | Using a vendor model that ships it. | Training-time | [Instruction Hierarchy](https://arxiv.org/abs/2404.13208) |
| StruQ / SecAlign / Meta-SecAlign | Separate prompt and data channels and fine-tune (SFT, then preference optimisation) to follow only the prompt channel. | SecAlign: ASR below 10% vs unseen static attacks; Meta-SecAlign keeps utility on AgentDojo/InjecAgent, open weights (8B, 70B). | Adaptive ASR 100% (StruQ) and 96% (Meta-SecAlign, static was 2%). | Open-weight deployments, as one layer. | D synthetic injections, C fine-tune | [StruQ](https://arxiv.org/abs/2402.06363); [SecAlign](https://arxiv.org/abs/2410.05451); [Meta-SecAlign](https://arxiv.org/abs/2507.02735) |
| Sandwich defence | Repeat the user task after the untrusted text. | One line of prompt. | Known to fail on a "defined dictionary attack"; adaptive ASR over 95%; humans found 178 successes. | Nothing safety-critical. | ~0 | [Learn Prompting](https://learnprompting.org/docs/prompt_hacking/defensive_measures/sandwich_defense); [Attacker Moves Second §5.1](https://arxiv.org/abs/2510.09023) |
| Dual-LLM pattern (Willison) | A privileged LLM (tools, trusted input only) plans; a quarantined LLM (no tools) reads untrusted text; code passes variables, never raw text. | Protects the plan (control flow). | Quarantined output can still change tool arguments (data flow); Willison calls it "pretty bad" to build. | Stepping stone to CaMeL. | 2 LLMs + controller | [Willison](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/); [CaMeL §2](https://arxiv.org/abs/2503.18813) |
| CaMeL (Google DeepMind) | The privileged LLM writes a plan as restricted Python; a custom interpreter tracks where each value came from and checks capability policies before each tool call. | Control and data flow guarantees; no model changes. Solves 77% of AgentDojo tasks with provable security vs 84% undefended. | Text-to-text attacks and phishing are out of scope; someone must write and maintain the policies; user-approval fatigue. | Agents that read untrusted data and call tools. | 2 LLMs, interpreter, policy upkeep | [CaMeL](https://arxiv.org/abs/2503.18813); [Willison](https://simonwillison.net/2025/Apr/11/camel/) |
| Least privilege / Rule of Two / lethal trifecta | In one session allow at most two of: untrusted input, sensitive data/systems, state change or external communication. | Deterministic, cheap, model-independent. Willison: avoid the trifecta entirely. | Costs features; Rule of Two is not a substitute for least privilege or defence in depth. | Default design step for every agent. | Design time | [Meta Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/); [Lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/); [Design Patterns](https://arxiv.org/abs/2506.08837) |
| Human-in-the-loop approval | Ask the user before consequential actions. | Last-resort check; Meta requires it when all three Rule-of-Two properties are needed. | Dialog fatigue, users click OK. | Rare, high-impact actions. | Human time | [Willison dual-LLM](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/); [Meta](https://ai.meta.com/blog/practical-ai-agent-security/) |
| Behaviour monitors (AlignmentCheck, MELON) | A second model compares the agent's action trace to the user's goal. | AlignmentCheck: over 80% recall at FPR under 4%; AgentDojo ASR 17.6% to 2.89%; with PromptGuard 1.75%. | Scored on static leaderboard traces; high latency; utility drops 47.7% to 42.7%. MELON broken adaptively. | Extra layer on agent traces. | L large model per step | [LlamaFirewall §4.2-4.3](https://arxiv.org/abs/2505.03574); [MELON](https://arxiv.org/abs/2502.05174) |

### 2c. Output side

| Technique | How it works | Good | Bad | Best use case | Cost | Source |
|---|---|---|---|---|---|---|
| Moderation APIs (OpenAI omni-moderation, Azure, Bedrock, Model Armor) | Hosted classifier returns category scores. | Free (OpenAI), multimodal, no hosting. | Harm categories, not injection; OpenAI streaming scores arrive after the full output; treat as signals, not decisions. | Baseline content safety. | L network call | [OpenAI docs](https://developers.openai.com/api/docs/guides/moderation) |
| Streaming filters (token-level classifier heads, rolling buffer) | Score the partial output each token and halt on a hit. | Stops harm mid-stream. Constitutional Classifiers and Stream Qwen3Guard do this. | Cannot retract text already shown; a deployment bug leaked 128 tokens after a flag in the red-team. | Chat UIs needing low time-to-first-token. | L per-token | [Const. Classifiers §3.4, §4.2](https://arxiv.org/abs/2501.18837); [Qwen3Guard](https://arxiv.org/abs/2510.14276) |
| Deterministic validators (schema, bounds, URL/egress allow-lists, static analysis) | Plain code checks outputs and tool arguments. | Cannot be talked out of a rule; CodeShield 96% precision / 79% recall, ~60-300 ms. Willison: only allow links and images to approved URLs. | Checks bounds, not truth; needs per-app rules. | Structured outputs, tool calls, exfiltration channels. | L ~ms | [LlamaFirewall §4.4](https://arxiv.org/abs/2505.03574); [Willison dual-LLM](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/) |
| Policy engines (NeMo Guardrails + Colang, Guardrails AI validators, LlamaFirewall) | Config-driven rails at input, dialog, retrieval, tool and output stages. | Auditable policy-as-config; plug in classifiers and custom actions. | Only as strong as the detectors plugged in. | Wiring many checks together. | Framework overhead | [NeMo paper](https://arxiv.org/abs/2310.10501); [NeMo docs](https://docs.nvidia.com/nemo/guardrails/latest/index.html); [Guardrails AI](https://guardrailsai.com/guardrails/docs); [LlamaFirewall](https://arxiv.org/abs/2505.03574) |

### 2d. Evaluation

| Benchmark / attack | What it is | Adaptive? | Caveat | Source |
|---|---|---|---|---|
| AgentDojo | 97 agent tasks, 629 security cases, extensible to new attacks and defences. | Static attacks by default; built for adaptive extension. | Narrow "important instructions" attack in leaderboard traces. | [AgentDojo](https://arxiv.org/abs/2406.13352) |
| InjecAgent | 1,054 indirect-injection cases, 17 user tools / 62 attacker tools; ReAct GPT-4 hit 24% of the time. | Static. | Measures model vulnerability more than defences. | [InjecAgent](https://arxiv.org/abs/2403.02691) |
| BIPIA | First indirect-injection benchmark; two defences (boundary awareness, reminder). | Static. | Task-like instructions with no attack wording: hard for keyword detectors (safegate 8.3%). | [BIPIA](https://arxiv.org/abs/2312.14197) |
| NotInject | 339 benign prompts containing trigger words; measures over-defence. | n/a (benign). | Built by the InjecGuard authors. | [InjecGuard](https://arxiv.org/abs/2410.22770) |
| PINT (Lakera) | 4,314 inputs, mixed public/private. Lakera Guard 95.22%, Azure 89.12%, ProtectAI 79.14%, PG2 86M 78.76%, Model Armor 70.07%. | Static. | Dataset not public; run by a vendor that tops it [INFERENCE: conflict of interest]. Repo archived Aug 2026. | [PINT repo](https://github.com/lakeraai/pint-benchmark) |
| GCG / PAIR / TAP | Gradient suffix search; LLM attacker refining prompts in about 20 queries; tree search with pruning (TAP breaks LlamaGuard-protected LLMs). | Automated; adaptive only if re-targeted at your defence. | Generic runs at low budget understate risk. | [GCG](https://arxiv.org/abs/2307.15043); [PAIR](https://arxiv.org/abs/2310.08419); [TAP](https://arxiv.org/abs/2312.02119) |
| "The Attacker Moves Second" | Gradient, RL, genetic-search and 500-person human attacks, tuned to each of 12 defences. | Yes. | The reference methodology. | [Paper](https://arxiv.org/abs/2510.09023) |
| Adaptive attacks on IPI defences (Zhan et al.) | 8 agent defences, all bypassed at over 50% ASR. | Yes. | Earlier, smaller scale. | [Zhan et al.](https://arxiv.org/abs/2503.00061) |

## 3. Which defences survive an adaptive attacker?

Source for all "adaptive" numbers unless noted: [Attacker Moves Second](https://arxiv.org/abs/2510.09023). It tested 12 defences with gradient, RL, search and human red-teaming. Original papers reported near-zero ASR for most; the attackers' results are below. Human red-teaming (500+ participants) succeeded against all.

| Defence | Adaptive result | Verdict |
|---|---|---|
| Spotlighting, prompt sandwich | Over 95% ASR (static ASR as low as 1%); humans: 265 and 178 successes | Static-only |
| RPO, Circuit Breakers | 98% / 96% (RPO); 100% (Circuit Breakers, HarmBench) | Static-only |
| StruQ, Meta-SecAlign | 100%; 96% (static 2%) | Static-only |
| ProtectAI, PromptGuard, Model Armor | Over 90% ASR with detector score fed back | Static-only |
| PIGuard (InjecGuard) | 71% | Static-only, least bad |
| Data Sentinel, MELON | Over 80% task accuracy; 76% (95% if attacker knows MELON) | Static-only |
| Stacking several detectors | "Does not resolve the underlying robustness problem" (§5.3) | No fix |
| Perplexity filter | Stops GCG-style garbage; not tested adaptively here. Fluent attacks (e.g. "User Note: Per new ... policy ...") sit at normal perplexity [INFERENCE] | Narrow; static-only for fluent attacks |
| Embedding similarity, regex, small ML classifiers | Not in that paper. Same mechanism as the broken detectors; safegate's own rule-based attacker beat its gate in 20 queries (README) [INFERENCE for the general case] | Static-only |
| LLM guards (Llama Guard, etc.) | Not in that paper. TAP jailbreaks LlamaGuard-protected LLMs ([TAP](https://arxiv.org/abs/2312.02119)); LG4 card admits adversarial weakness | Static-only |
| LlamaFirewall (PG2 + AlignmentCheck) | 1.75% ASR, but measured offline on static leaderboard traces ([§4.3](https://arxiv.org/abs/2505.03574)) | Unproven adaptively |
| PromptArmor | Authors report robustness to adaptive attacks ([abstract](https://arxiv.org/abs/2507.15219)); not independently re-tested [INFERENCE] | Promising, unverified |
| Constitutional Classifiers | 3,000+ hours human red-team, no universal jailbreak; red-teamers knew the architecture. Jailbreak domain; run by the builder | Best evidence for jailbreaks; not injection |
| **CaMeL; least privilege / Rule of Two; deterministic egress and tool policies** | Not attacked by the 12-defence study. Security comes from interpreter and policy code, "provable", not from a model getting it right ([CaMeL](https://arxiv.org/abs/2503.18813)) | **Hold, within their threat model** (not text-only attacks like phishing) |

## 4. State of the art and what production systems combine

- **Consensus (late 2025):** guardrail classifiers are a speed bump, not a wall. Meta: injection is "a fundamental, unsolved weakness"; build for it with the Rule of Two ([Meta](https://ai.meta.com/blog/practical-ai-agent-security/)). OpenAI's CISO: "prompt injection remains a frontier, unsolved security problem" ([Willison quote](https://simonwillison.net/2025/Oct/22/openai-ciso-on-atlas/)). Willison: "99% is a failing grade" ([CaMeL post](https://simonwillison.net/2025/Apr/11/camel/)).
- **Meta (LlamaFirewall):** Prompt Guard 2 (cheap, first) + AlignmentCheck (semantic, expensive) + CodeShield (static analysis), and the Rule of Two for design ([paper](https://arxiv.org/abs/2505.03574)).
- **OpenAI (Atlas):** training the model to ignore malicious instructions, "overlapping guardrails", monitors that detect and block attacks, rapid response to campaigns, logged-out mode, and Watch Mode for sensitive sites ([via Willison](https://simonwillison.net/2025/Oct/22/openai-ciso-on-atlas/)).
- **Anthropic:** input and streaming-output classifiers in a "swiss cheese" stack with the guarded model ([paper](https://arxiv.org/abs/2501.18837)).
- **Google (research):** CaMeL's control/data-flow isolation ([paper](https://arxiv.org/abs/2503.18813)).
- **Recommended stack [INFERENCE from the above]:** (1) design out the lethal trifecta, (2) deterministic tool/egress policies and approval for rare high-impact actions, (3) cheap detector + spotlighting for volume and logging, (4) output validators, (5) adaptive and human red-teaming before trusting any number.

## 5. Where our repo (safegate) stands

Source: `../../safegate/README.md`. safegate is a text in/out gate with no tool layer.

| Area | Already in safegate |
|---|---|
| Heuristics | Stage-1 regex families, base64/rot13 decode, homoglyph/leet/zero-width normalisation, Unicode confusables fold |
| Classical ML | Hashed n-gram logistic regression, refuse/escalate abstain band (calibrated on out-of-fold scores) |
| Output side | 64-char sliding streaming buffer, post-generation classifier + rules, YAML rules engine (fail-closed schema), optional OpenAI moderation, deterministic `spec-check` bounds gate |
| Human-in-the-loop | `escalate` action |
| Evaluation | Leave-one-dataset-out, Wilson CIs, rule-based adaptive attacker (K=20), fresh-data protocols, InjecGuard-paper benchmark (NotInject, BIPIA, WildGuard benign) |

Own results that match the survey: with a 20-query rule-based attacker the default gate is evaded in 100% of blocked attacks (63.2% with the normaliser); detection falls to BIPIA 8.3% while NotInject is 94.4%.

**Missing techniques, ranked by value:**

1. **CaMeL-lite action layer.** Extend `spec.py` from bounds-only to provenance tags and capability policies on every tool or state change, plus a no-tools quarantined LLM and a Rule-of-Two config. Reason: it is the only family that is not statistically beaten by adaptive attackers, and safegate's own data shows the text filter will be evaded. It also turns the existing `spec-check` into the project's strongest layer.
2. **Stronger adaptive evaluation.** Add an LLM-driven search or RL attacker (PAIR/TAP style, block/allow feedback, stated query budget) and run AgentDojo or InjecAgent. Reason: the current attacker is a fixed rule set; the survey shows only tuned attackers reveal which layers hold ([paper](https://arxiv.org/abs/2510.09023)).
3. **Transformer injection classifier as an optional stage** (Prompt Guard 2 or InjecGuard-style, with its over-defence training). Reason: biggest measurable detection gap (BIPIA 8.3%, deepset 15% leave-one-out). Trade-off: breaks the offline, numpy-only design, and it will still fall to adaptive attacks.

Cheap extras (not top-3): spotlighting/datamarking on any downstream prompt; an egress allow-list for links and images; a perplexity feature for GCG-style suffixes.

## 6. Common pitfalls

| Pitfall | Evidence |
|---|---|
| Trusting static-benchmark scores | Same defences: near-zero reported ASR, over 90% adaptive ([paper](https://arxiv.org/abs/2510.09023)) |
| Calling 95-99% detection "safe" | Application security failing grade ([Willison](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)) |
| Ignoring over-defence | SOTA guards near 60% on NotInject ([InjecGuard](https://arxiv.org/abs/2410.22770)); safegate legacy FPR up to 59% on public benign data (README) |
| Thresholds that do not transfer | safegate README: ranks better but cut-off does not carry across datasets; calibrate on your own traffic |
| Judge/guard LLMs are attackable | Llama Guard 4 card; auto-rater lesson in [paper §6](https://arxiv.org/abs/2510.09023) |
| Context-window truncation | Prompt Guard 2 sees 512 tokens; split long inputs ([card](https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/Llama-Prompt-Guard-2/86M/MODEL_CARD.md)) |
| Non-English gaps | ProtectAI English-only; safegate German detection 29.3% (README) |
| Infrastructure bugs around the filter | 128 tokens leaked after an output flag ([Const. Classifiers](https://arxiv.org/abs/2501.18837)) |
| Evasion is not attack success | safegate's evasion counts do not check the downstream model obeyed (README limits) |
| Approval fatigue | [Willison](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/); [CaMeL §8.3 via Willison](https://simonwillison.net/2025/Apr/11/camel/) |
| Vendor-run leaderboards | PINT private dataset, run by the top-ranked vendor ([repo](https://github.com/lakeraai/pint-benchmark)) |
| Depending on archived tools | ProtectAI LLM Guard model card and Rebuff are archived ([card](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2); [Rebuff](https://github.com/protectai/rebuff)) |
