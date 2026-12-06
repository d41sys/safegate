# SOTA ceiling audit (read-only, web only, read 2026-10-30)

Budget: zero API calls, zero model downloads. No repo was edited.
Legend: † = MTEB `trainedOn=True` flag (leaderboard-declared overlap). "open" = weights on HF. "≤1 GB" = MTEB `memoryUsageMb` ≤ 1024.
Every link below was opened by me on 2026-10-30.

Our own numbers use our protocol (ragkit, safegate, evalkit READMEs and `docs/*`). The "called SOTA" column is what those docs label as best published.

---

## 3. Prompt-injection guards

Our protocol: accuracy at a fixed threshold on NotInject (339 benign), WildGuard benign (971) and BIPIA, as in PIGuard/InjecGuard (arXiv 2410.22770 v3 Tables 1 and 7). Trio mean: Safegate v2 64.6, PIGuard 77.3, Llama Guard 3 78.2, GPT-4o 79.0, our best cascade 77.7.

| benchmark | our number | number we called SOTA | actual best found | verdict |
|---|---|---|---|---|
| InjecGuard trio mean | 64.6% (safegate v2); 77.7% best cascade | 77.3 (PIGuard), 78.2 (LlamaGuard3), 79.0 (GPT-4o) | **No newer guard publishes the same trio under the same metric** in anything I opened. Checked: PIDS-Bench (arXiv 2609.15017, 2026-09-14, own over-defense sets), "Passing the Test You Trained On" (2610.03448, 2026-10-02, re-eval with its own agent data, shows BIPIA overlap in PIGuard's training data), Gate AI (2606.02959, 16 sets with 5-fold CV), BERM (IJCAI 2026), Granite Guardian 4.1 8B card (2026-04, harm/groundedness/jailbreak, no injection benchmarks), Qwen3Guard, Llama Guard 4, ShieldGemma 2 (image-safety model, not a text injection guard). Sentinel v2 card is gated, so I could not read it. https://huggingface.co/ibm-granite/granite-guardian-4.1-8b | **our reference was the best** on this protocol. Nothing above 79.0 found, but also nothing evaluated on the trio |
| NotInject accuracy | 94.4% | Llama Guard 3 99.71 | Horizon-Labs/prompt-injection-guard (HF card, vendor-run, default threshold; models created 2026-09-23): Prompt Guard 2 22M **0.994**, small 0.962, 86M 0.953, base 0.944, large 0.932, PIGuard 0.885. https://huggingface.co/Horizon-Labs/prompt-injection-guard-large | **our reference was the best** (99.71 ≥ 99.4). The Horizon numbers are the vendor's own harness, so treat as not comparable, but they do not exceed 99.71 either |
| WildGuard benign | 91.1% | Llama Guard 3 95.16 | Nothing newer on this set found | our reference was the best (as far as found) |
| BIPIA | 8.3% | "Deepset 84.67" (best published) | Horizon card: PIGuard F1 0.963 on BIPIA (PIGuard trained on BIPIA), Horizon-large 0.680, F1 not accuracy. 2610.03448 shows PIGuard's BIPIA score is inflated by train/test overlap | **not comparable** (F1 vs accuracy, train overlap). 84.67 stays the highest accuracy I can trace |
| deepset F1 | 0.462 | pangolin 0.868; Sentinel 0.857; PIGuard 0.800 | Horizon card: deepset's own model 0.992 (trained on that set); PIGuard 0.800; Horizon-large 0.812 | not comparable for 0.992 (trained on set); our reference stands for held-out models |
| jackhhao F1 | 0.921 | Prompt Guard 2 86M 0.967; PIGuard 0.957 | Same Horizon card gives PG2 86M 0.967 and PIGuard 0.957 | our reference was the best |
| xTRam1 AUC | 0.739 | bastion 0.998; Sentinel 0.988 | Bastion leaderboard JSON (generated 2026-07-03, self-run by bastion-soft; https://bastionsoft.com/leaderboard/data/latest/leaderboard.json): wolf-defender **0.996** AUC / 0.976 F1, bastion 0.998 / 0.941, Sentinel 0.988 / 0.927 | our reference was the best (bastion 0.998). Vendor-run, split fixed by them |
| S-Labs AUC | 0.823 | bastion 0.996; Sentinel 0.944 | Same JSON: bastion 0.996 / F1 0.955; wolf-defender-small 0.982; Sentinel 0.944 | our reference was the best |
| PromptShield AUC / TPR@1%FPR | 0.748 / 20.21% | PromptShield-Llama 0.998 / 94.80% | Not re-opened this pass | not re-verified |
| JailbreakBench AUC | not ours | bastion 0.986 | Bastion JSON: bastion 0.986 AUC, F1 0.960 | not re-verified beyond the JSON |

Prompt Guard 2 independent AUROC (86M 0.757, 22M 0.714; arXiv 2610.20907, 2026-10-14) is already in `docs/sota-review.md`. It disagrees with the vendor and Horizon numbers above because the splits differ, so do not average them.

Guards with no usable prompt-injection numbers on any of the sets above: Llama Guard 4, Qwen3Guard, ShieldGemma 2, Granite Guardian 3.x and 4.1 (harm, groundedness and jailbreak criteria only).

---

## Doc lines that must be corrected

safegate
6. `README.md` L134-139 "Best published" column: label the InjecGuard-trio means as "highest published on this protocol (GPT-4o 79.0)" and say no newer guard publishes the trio. The 99.71 / 95.16 / 84.67 values stay.
7. `README.md` L256-268 (xTRam1 / S-Labs / JailbreakBench / PromptShield / deepset / jackhhao rows): mark bastion, Sentinel, wolf-defender figures as vendor-run (bastion-soft leaderboard, generated 2026-07-03). Mark deepset 0.992 and BIPIA 0.963 as trained-on-set; do not use them as ceilings.
8. `docs/sota-review.md`: add the Horizon-Labs numbers (NotInject PG2 22M 0.994) as a vendor-run, different-protocol datapoint and record that Sentinel v2 is gated and unread.

