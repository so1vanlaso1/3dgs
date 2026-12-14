# CounterfactualGS research tracker

**Working title**  
CounterfactualGS — Efficient Lookahead Structural Optimization for Generalizable 3D Gaussian Splatting

**Research question**  
How much novel-view reconstruction quality can be recovered by evaluating alternative structural decisions before A05-Abs commits to them, and does the gain survive when the cost of looking ahead is included?

**Last updated** 2026-11-29  
**Current status** Stage 1–4 deliverables are complete. Stages 1 and 2 passed. Stages 3 and 4 closed with their advancement gates unmet.  
**Decision** Retain native A05-Abs as the baseline. The relocation, split-configuration and timing screens produced no replicated oracle advantage. The sparse and short-continuation benchmarks have complete measurements. Formal Stage 5 advancement remains on hold. [Stage 1–4 closeout](EXPERIMENT_LOG.md#2026-11-29---closed-the-stage-14-investigation)  
**Experiment history** [Tracker creation](EXPERIMENT_LOG.md#2026-11-28---created-the-counterfactualgs-research-tracker) · [Protocol revision](EXPERIMENT_LOG.md#2026-11-28---revised-the-counterfactualgs-research-protocol) · [Stage 1 completion](EXPERIMENT_LOG.md#2026-11-28---completed-stage-1-literature-audit-and-hypotheses) · [Stage 1 conclusions](EXPERIMENT_LOG.md#2026-11-28---stage-1-conclusions-and-stage-2-handoff) · [Stage 2 closeout](EXPERIMENT_LOG.md#2026-11-29---completed-stage-2-on-the-local-gtx-1660-super) · [Stage 3 closeout](EXPERIMENT_LOG.md#2026-11-29---completed-stage-3-on-the-local-gtx-1660-super)

## How to keep this file current

Use **Planned**, **In progress**, **Blocked**, **Complete**, or **Stopped** for stage status. Mark a stage Complete when its evidence and exit decision are recorded. A completed experiment can lead to a stop decision. For each run, decision, or protocol change, add the dated record to the [experiment log](EXPERIMENT_LOG.md). Update the stage status and evidence link here. Keep earlier run IDs and results so changed protocols remain traceable.

| Stage | Milestone | Status | Evidence or decision |
| --- | --- | --- | --- |
| [1](#stage-1--literature-and-hypotheses) | Literature and hypotheses | Complete | [research_gap.md](research_gap.md) · [STAGE1_RESULT.md](../stages_result/STAGE1_RESULT.md) |
| [2](#stage-2--baseline-and-instrumentation) | Reproducible A05-Abs baseline | Complete | [Replay report](../results/stage2_bonsai_local_ordered_20261129/replay_report.md) · [Closeout](EXPERIMENT_LOG.md#2026-11-29---completed-stage-2-on-the-local-gtx-1660-super) |
| [3A](#cf-001a--split-candidate-ranking) | Rank candidates for the same split | Complete | 0/16 cleared both folds · [Findings](../results/stage3_local_20261129/cf001a_findings.md) |
| [3B](#cf-001b--operation-selection) | Choose an action for the same region | Complete | 1/16 cleared both folds · [Findings](../results/stage3_local_20261129/cf001b_findings.md) |
| [3C](#cf-001c--fixed-budget-redistribution) | Redistribute capacity at fixed count | Complete | 0/12 cleared both folds in the original study. In the fresh relocation screen, 0/4 regions passed. [Original findings](../results/stage3_local_20261129/cf001c_findings.md) · [Replication](../results/relocation_replication_20261129/report.md) |
| [4](#stage-4--local-counterfactual-optimization) | Efficient sparse local evaluator | Complete | Evaluation complete. The advancement gate remains unmet. [Report and follow-up](../stages_result/STAGE4_RESULT.md) |
| [5](#stage-5--structural-utility-prediction) | Optional predictor | Planned | Evaluate if Stage 4 profiling leaves a material search cost |
| [6](#stage-6--generalization-aware-controller) | Training integration | Planned | Pending Stage 4 evaluator |
| [7](#stage-7--resource-constrained-search) | Capacity redistribution | Planned | Pending working controller |
| [8](#stage-8--benchmarks-and-ablations) | Matched evaluation | Planned | Pending frozen method and protocols |
| [9](#stage-9--paper-and-reproducibility) | Manuscript and release | Planned | Pending verified results |

The supplied roadmap gives planning checkpoints at weeks **4, 7, 12, 16, 19, and 24** for the baseline, oracle decision, local evaluator, controller, budgeted version, and manuscript respectively. Use week numbers for planning when a start date is set.

The essential path is oracle evidence, sparse local evaluation, and an integrated controller. Separate-view evaluation and fixed-budget redistribution are high priorities. Learned prediction, merge, SH conversion, and rollback depend on evidence or a measured bottleneck.

## A05-Abs foundation

- The archived A05-Abs study uses absolute gradients, a growth threshold of `0.0008`, Long-Axis Split, budgeted candidate selection, and residual fallback disabled. Treat that documented setup as the reference configuration. Freeze the exact CF-001 variant and its cap, resolution, schedule, initialization and seed in the run manifest. [A05-Abs results](A05_ABSGRAD_RESULTS_20261107.md) · [A05 experiment driver](../scripts/research_a05.py) · [Configuration builder](../scripts/research_campaign.py)
- The primary control is native A05-Abs. Include conventional adaptive density control (ADC) as a separate comparator. Existing studies can guide development. The archived A05-Abs development views have prior exposure, so record view history before assigning an independent test split. [A05-Abs protocol](A05_ABSGRAD_RESULTS_20261107.md)
- The actual number of binding growth events matters for ranking claims. At each event, log eligible candidates, available slots, selected IDs and before/after counts. Ranking changes which eligible candidates are selected only when positive available slots are fewer than eligible candidates. [BudgetStrategy](../gsplat/strategy/budget.py)
- The checkout has `data/bonsai_factor2/` with images, sparse reconstruction and a dataset manifest. Verify image IDs, poses, intrinsics, resolution and mapping to benchmark camera IDs before reuse. Record any builder or data change in the manifest.
- At inspection revision `f5773729`, the trainer saves weights at scheduled checkpoints and a post-update splat snapshot at the end. The `--ckpt` path runs evaluation. Counterfactual replay still needs full training-state restore and a verified fork point. [Trainer](../examples/simple_trainer.py)

| Existing code | Planned reuse and verification |
| --- | --- |
| [CCD mechanism study](../scripts/ccd_mechanism.py) | Reuse snapshot, restore, lineage, and matched-branch patterns. The CCD harness has its own update loop and uses random splitting for its interventions. Verify replay through the A05-Abs training path and retain Long-Axis Split. |
| [Split disturbance measurement](../scripts/measure-split-disturbance.py) | Reuse immediate before/after rendering and distortion measurements for horizon 0. Validate the fixed region and matched KEEP comparison in CF-001A. |
| [BudgetStrategy](../gsplat/strategy/budget.py) and [strategy operations](../gsplat/strategy/ops.py) | Reuse native eligibility, ranking, slot accounting, lineage hooks, and structural operations where applicable. Audit optimizer state and active IDs after each action. |
| [A05 experiment driver](../scripts/research_a05.py) | Use the archived configuration as the reference for A05-Abs behavior. Record pilot overrides in the manifest. |
| [Sparse rasterization tests](../tests/test_sparse_rasterize.py) and [tile layout tests](../tests/test_sparse_tile_layout.py) | Use sparse/dense output and gradient comparisons as a starting point. Verify affected-tile coverage, compositing contributors, and utility agreement on actual branch trajectories in Stage 4. |

## Stage 1 — Literature and hypotheses

**Question** Which density-control limitations can matched post-intervention trajectories isolate?

- [x] Build a comparison table covering actions, decision scores, optimization horizon, view roles, resource costs, and evidence. For every method, verify whether it compares alternative actions after subsequent parameter updates, includes a matched KEEP continuation, and scores utility on separate development views. Record the version, section, and any open questions.
- [x] Read the closest comparisons first. Check LeGS for its learned policy and reward, Unified Loss-Aware ADC for local Taylor surrogates, SteepGS for its split criterion, and MH-3DGS for proposal acceptance. Extend the table to 3DGS, AbsGS, Pixel-GS, Taming 3DGS and 3DGS-MCMC. [LeGS](https://proceedings.mlr.press/v306/ning26e.html) · [Unified Loss-Aware ADC](https://arxiv.org/abs/2611.02044) · [SteepGS](https://arxiv.org/abs/2505.05587) · [MH-3DGS](https://hjhyunjinkim.github.io/MH-3DGS/) · [3DGS](https://arxiv.org/abs/2308.04079) · [AbsGS](https://arxiv.org/abs/2404.10484) · [Pixel-GS](https://arxiv.org/abs/2403.15530) · [Taming 3DGS](https://arxiv.org/abs/2406.15643) · [3DGS-MCMC](https://3dgs-mcmc.github.io/)
- [x] Read BlitzGS v2 §3.2 and Appendix F for its survival-prediction gate and checkpoint-based oracle for whether spawned children survive. Compare its label, action space, and evaluation protocol with post-update distortion utility. Review RDO-Gaussian for rate–distortion optimization, SPARE-GS for regional allocation under a budget, and ARGP for recoverable pruning. The detailed overlap audit is part of Stage 1. [BlitzGS v2](https://arxiv.org/html/2605.13794v2) · [RDO-Gaussian](https://arxiv.org/abs/2406.01597v2) · [SPARE-GS](https://arxiv.org/abs/2607.16624v1) · [ARGP](https://ieeexplore.ieee.org/abstract/document/11421426)
- [x] Give each hypothesis a primary metric, planned comparison and outcome that would weaken it. Record a candidate contribution and the closest overlap. The working distinction to investigate is whether realized post-update branch gains on separate development views change decisions and can be approximated within a useful compute budget.

| ID | Hypothesis | Planned evidence |
| --- | --- | --- |
| H1a | Lookahead can find better split candidates than native A05-Abs at the same growth allowance. | CF-001A paired ranking regret with the split operator held fixed. |
| H1b | Lookahead can improve the choice of operation in a fixed region. | CF-001B paired operation regret with the target region fixed. CF-001C tests whether this extends to capacity redistribution at identical live counts. |
| H2 | Immediate gain can misrank later interventions. | Stage 3 rank correlation, best-action changes and regret when selecting at step 0 and scoring later. |
| H3 | Optimization-view gains can diverge from novel-view gains. | Stage 3 paired train versus structural-validation utility, then Stage 6 evaluation on independent test views. |
| H4 | Local evaluation can approximate full-scene utility. | Stage 4 utility retention and regret, including harmful decisions, runtime, and peak VRAM on shared branches. |
| H5 | Lookahead improves quality at matched resources and compute. | Stages 6–8 test quality against A05-Abs and strong baselines, charging selection overhead. |

**Deliverable** [research_gap.md](research_gap.md) (detailed Stage 1 log: [STAGE1_RESULT.md](../stages_result/STAGE1_RESULT.md)) with related work and testable hypotheses.  
**Exit** Document a falsifiable distinction from the closest work and identify the controls needed to test it.  
**Status and exit decision** Complete on 2026-11-28. The surveyed methods establish precedents for delayed action diagnostics (LeGS) and survival-based checkpoint replay (BlitzGS). The open contribution is whether delayed development-view distortion from matched edit and `KEEP` branches yields useful decisions under a binding budget and can be preserved by sparse local evaluation. Earlier A05 and CCD work provides local branch precedents. H1a–H5 remain open. [Stage 1 findings](../stages_result/STAGE1_RESULT.md#1-stage-1-completion-summary--exit-decision)

## Stage 2 — Baseline and instrumentation

**Question** Can A05-Abs reproduce the same optimization trajectory from a restored state?

**Status and exit decision** Complete on 2026-11-29. The local GTX 1660 SUPER pilot passed the original exit criteria with fixed-order raster backward. All four 7,000-update arms completed. Native replay matched exactly through 100 updates, and three independent `KEEP` restores yielded zero measured MSE differences at every horizon and region scale. The step-600 fork qualified with 13,929 eligible parents and 1,592 slots. [Verified run status](../results/stage2_bonsai_local_ordered_20261129/status.json) · [Experiment log](EXPERIMENT_LOG.md#2026-11-29---completed-stage-2-on-the-local-gtx-1660-super)

- [x] Freeze the official benchmark test cameras and split original training cameras into optimization and structural-validation views. Save the manifests and the exposure audit. Use the same optimization views for paired controls. Include native A05-Abs and conventional ADC using all original training views as references for the cost of reserving validation views.
- [x] Freeze the Bonsai baseline manifest with the revision, settings, initializer and input hashes, camera order, seed, environment and hardware. Record the actual settings and memory feasibility. Kitchen, Garden, 30,000 updates and additional seeds remain proposed for later comparisons.
- [x] Instrument persistent Gaussian and parent IDs through topology changes. Record counts, eligibility, rank, action history, optimizer state, parameter bytes and tile workload. Add measurements as required by later experiments.
- [x] Save a full-state snapshot at the pre-refinement boundary with Gaussian parameters and IDs, optimizer moments, scheduler and strategy state, RNGs, camera order and cursor, refinement phase, next update and SH schedule phase.
- [x] Compare uninterrupted native execution with a native-event replay from the same fork and camera order. Repeat independent `KEEP` restores and check IDs, counts, learning rates, finite parameters, renders and losses against declared tolerances.

**Deliverable** [Baseline manifest](../results/stage2_bonsai_local_ordered_20261129/baseline_manifest.json) · [Split audit](../results/stage2_bonsai_local_ordered_20261129/splits.json) · [Fork checkpoint](../results/stage2_bonsai_local_ordered_20261129/fork_pre_refine.pt) · [Replay report](../results/stage2_bonsai_local_ordered_20261129/replay_report.md) · [Verified evidence ZIP](../results/stage2_bonsai_local_ordered_20261129.zip)  
**Exit** Matched replay through 100 updates met the declared tolerances and established `KEEP` noise for the Bonsai pilot.

## Stage 3 — Counterfactual oracle

**Question** Can full-scene lookahead identify materially better structural decisions at matched representation resources?

### CF-001 — Structural counterfactual feasibility

| Experiment | Hold fixed | Compare |
| --- | --- | --- |
| [CF-001A](#cf-001a--split-candidate-ranking) | Long-Axis Split, shared eligible pool, split count within each scale | Native, residual, random, and oracle candidate ranking |
| [CF-001B](#cf-001b--operation-selection) | Target region, input state, and optimization horizon | KEEP, SPLIT, PRUNE, and RELOCATE |
| [CF-001C](#cf-001c--fixed-budget-redistribution) | Live Gaussian count and optimization horizon | KEEP, RELOCATE, and paired PRUNE + SPLIT under simple and oracle policies |

#### Shared branch protocol and utility

- [x] Form intervention groups by 3D proximity and shared image-space visibility. Measure micro (1 Gaussian), small (initially 16–32), regional (initially 64–256), and event-level scales. Run small and regional groups in the first ranking pilot. Log group construction, eligible IDs, shared views, and available slots. Treat groups from the same event or scene as related observations.
- [x] Register each run before inspecting utility. Freeze the action definitions, proposal pool, masks, horizons, primary distortion, noise rule, effect threshold, controls, and GPU/time allowance. Declare how to handle infeasible actions and record them in the branch data.
- [x] Restore the same full state for each branch, then apply the intervention and run branches sequentially using the same ordered cameras and controlled RNG. Preserve the native update order at the fork. Pause further topology changes and opacity resets during the branch window.
- [x] Compute $G_W(a) = D(S_{\mathrm{KEEP}}^W) - D(S_a^W)$ after the intervention and $W$ matched optimizer updates. Use fixed affected pixels across actions and horizons, fixed unrelated regions as controls, and full-image distortion to check for damage elsewhere. Record absolute utility and relative utility $G_W(a) / \max(D(S_{\mathrm{KEEP}}^W), \eta)$, with a preregistered positive distortion floor $\eta$.
- [x] Estimate $\epsilon_{\mathrm{noise}}$ from repeated independent KEEP restores using the same metric, region scale, and horizon as the branch outcome. Calibrate $\epsilon_{\mathrm{practical}}$ from the minimum useful effect and freeze it before scoring alternatives. Regard gain as material when $G_W(a) > \max(\epsilon_{\mathrm{noise}},\epsilon_{\mathrm{practical}})$. Apply the same idea to paired policy differences using their replay noise. Record raw gains, harmful outcomes, uncertainty, and near-ties. Carry the uncertainty into any later predictor labels.
- [x] Choose the offline oracle on one development fold and score its chosen action on independent development views or use cross-fitted folds. Report same-view best-of-branches utility as an in-sample reference. Keep the official test views sealed until the method and hyperparameters are frozen.
- [x] Write one record per event, group, action, horizon, and view set. Include parent IDs, selection policy, checkpoint and camera hashes, signed and relative utility, realized count and bytes, elapsed time, peak VRAM, and branch validity. Measure an equal-wall-time ordinary continuation as a cost diagnostic.

#### CF-001A — Split candidate ranking

| Setting | Proposed value |
| --- | --- |
| Foundation | Shared A05-Abs checkpoint and native A05-Abs primary control |
| Scene and seed | Mip-NeRF 360 Bonsai, seed 42, audited in the local Stage 2 pilot |
| Fork point | Verified pre-refinement checkpoint at step 600, the first qualifying binding event in the registered window |
| Binding check | Native eligible count exceeds available growth slots. Freeze the minimum slot count for each tested group size and an event-search window before reviewing utility. |
| Split sizes | 1, 16, and 64 parent Gaussians initially. Record unsupported sizes and their available slots. Reserve native event-size comparisons for follow-up. |
| Actions | KEEP and native A05-Abs Long-Axis Split |
| Candidate policies | Native A05-Abs rank, residual rank, seeded random rank, and offline oracle over prespecified eligible proposals |
| Horizons | 0, 10, 25, 50, 100 matched updates. Freeze the primary delayed horizon before scoring branches. |
| Resolution | Roughly 480p, confirm dimensions and intrinsics after scaling |
| Primary outcome | Paired development-view utility difference between oracle-ranked and native-ranked splits at the same size. Report gain versus KEEP for each policy. |
| Secondary outcomes | Full-image and unrelated-region distortion, realized count/bytes, elapsed time, peak VRAM, and immediate versus delayed disagreement |

- [x] Check the native strategy’s selected IDs and slot arithmetic at the fork. Freeze one candidate pool and the grouping procedure for all rankings. Use native ordering within each eligible group or choose among common group proposals by native score. Label the resulting fixed-size control as restricted native ranking. Compare the actual native event separately with event-level branches at its realized split count and any common pruning held fixed.
- [x] Match the number of realized additions across SPLIT policies at each scale. KEEP has zero additions and anchors utility. For policy comparisons that select different regions, use the same preregistered evaluation mask formed from the union of eligible proposal regions, with optional per-region diagnostics.
- [x] Predeclare a maximum proposal count per scale and a sequential pilot budget. Reuse the common KEEP trajectory for paired utility estimates after repeated KEEP restores establish noise. Use the same measured trajectory for all five horizons.
- [x] Report whether H1a shows a usable ranking gap and whether it depends on scale. Include H2 and H3 diagnostics where the view and horizon contrasts support them. Repeat positive or inconclusive outcomes at additional eligible events before drawing a cross-scene conclusion.

#### CF-001B — Operation selection

- [x] Reuse fixed regions and matched replay. Compare KEEP (count change 0), SPLIT (+1 per parent), PRUNE (−1 per removed Gaussian), and RELOCATE (0). Freeze the prune and relocate proposals and their optimizer-state treatment before comparing actions.
- [x] Repeat small and regional groups where feasible. Report action regret and harmful-action rate within each region. Interpret comparisons with changing counts alongside CF-001C.

#### CF-001C — Fixed-budget redistribution

- [x] Start with a shared Gaussian count. Compare KEEP, RELOCATE, and one PRUNE paired with one SPLIT, with no net count increase. Apply capacity release before the corresponding split if necessary to respect the live ceiling. Match realized counts and SH layout, and report allocated bytes and peak count during each operation.
- [x] Compare lookahead against a fixed-count heuristic on the same proposal pool, such as moving capacity from low-opacity donors to native-ranked split recipients. Predeclare donor/recipient eligibility and avoid overlapping edit targets. Use masks covering both regions and monitor donor-region and full-image losses. Report operation- and event-level outcomes separately.

**Deliverables** Intervention dataset, analysis script or notebook, and one findings note per experiment.  
**Scientific gate** Advance to Stage 4 for a decision type when its oracle advantage over the matched native or fixed-count control clears the noise and practical margins on independent development views and repeats across relevant events, groups, scenes, and seeds. Record the diagnostic equal-wall-time result alongside it. If the signal remains unresolved, choose the smallest informative replication. If the matched-resource gap stays negligible, revise or stop that line of work.  
**Status and exit decision** Complete on 2026-11-29. Close Stage 3 with no Stage 4 advancement under the registered replication gate. 244 valid branches and 4,420 intervention records across four registered forks. [Stage 3 report](../results/stage3_local_20261129/stage3_report.md) · [Verification](../results/stage3_local_20261129/verification.json) · [Experiment log](EXPERIMENT_LOG.md#2026-11-29---completed-stage-3-on-the-local-gtx-1660-super)

**Targeted replication** The follow-up used seed 44 on Bonsai and Garden with two preregistered regions per checkpoint. At 100 updates, relocation cleared the material margin against both matched controls in 0/8 fold comparisons. All 14 trajectories passed the replay, camera and count checks. Close the tested 16-Gaussian relocation line. [Report](../results/relocation_replication_20261129/report.md) · [Closeout](EXPERIMENT_LOG.md#2026-11-29---closed-the-fixed-count-relocation-replication)

**Event-scale follow-ups** With native split parents and prune IDs matched, the split-configuration search cleared the 100-update margin in 1/8 scoring directions and in both directions on 0/4 forks. Deferring the same native split or prune operations cleared the margin in 0/8 directions at 100 and 0/8 at 200 updates. The separate matched-time diagnostic favored ordinary native over topology-frozen optimization by 1.023 dB on Bonsai and 0.579 dB on Garden, with native using more Gaussians. [Split configurations](../results/split_event_fixed_prune_20261129/report.md) · [Event timing](../results/refinement_timing_screen_20261129/report.md) · [Matched-time control](../results/a05_matched_time_20261129/report.md)

## Stage 4 — Local counterfactual optimization

**Question** How much of the full-scene oracle’s decision quality survives cheaper evaluation?

- [x] Treat sparse local evaluation as the primary technical contribution. Carry forward the decision type with the clearest Stage 3 evidence.
- [x] Use Stage 3 branches as L0. Implement L1 by updating the intervention and relevant neighbors while rendering the full scene. Verify frozen parameters and optimizer state.
- [x] Profile L1 and test L2 using affected tiles and cameras with all Gaussian contributors needed for depth-ordered compositing. Verify how projected support changes as branches optimize. Include context needed by patch-based losses. Compare sparse and dense outputs and gradients on representative edits. Explore L3 reuse of projection, visibility, and compositing state if profiling and dependency checks support it.
- [x] On matched branches, report utility retained relative to native ranking or the relevant fixed-count control. For a materially positive full-oracle gap, use $(G_{\mathrm{local\ choice}} - G_{\mathrm{control}}) / (G_{\mathrm{full\ oracle}} - G_{\mathrm{control}})$, with all choices scored by the same full-scene evaluation on independent development views. Report eligible case counts, signed regret for all evaluated cases, and the frequency and magnitude of harmful decisions. Treat agreement and Spearman correlation as diagnostics.
- [x] Measure synchronized wall time and peak VRAM. Charge proposal building, neighborhood and tile setup, optimization, rendering, and validation used for selection. Compare against the full evaluator using the same candidate pool and horizons.

**Deliverable** Local evaluator and an accuracy, time and memory report by approximation level.  
**Computational gate** Carry forward an approximation that recovers enough material oracle utility at substantially lower evaluation cost, with acceptable harmful-decision risk. Use the targets below to set acceptance criteria before formal comparison.

**Status and exit decision** Complete on 2026-11-29. The original sparse pilot missed the speed, retention and harm targets on eight size-16 regions. L1 and L2 selected the same edits across all horizons. L3 ended at dependency review. A separate full-frame 10-update evaluator ran 5.70× faster than the 100-update comparator and introduced zero new material harms on the split-configuration pools. Its 92.65% retention came from one eligible scoring direction. Stage 3 still supplies no replicated decision family for formal progression. [Preregistered criteria](../stages_result/STAGE4_PROTOCOL.md) · [Accuracy, time and memory report](../stages_result/STAGE4_RESULT.md)

## Stage 5 — Structural utility prediction

**Optional question** Can inexpensive pre-action features reduce total evaluation cost beyond the sparse evaluator alone?

- [ ] Trigger predictor work only if the Stage 4 profile leaves a meaningful branch-selection cost. Build labels from verified oracle branches, treating gains within the replay and practical margins as uncertain. Compare the current A05-Abs ranking, linear regression, boosted trees, and a small MLP in order of complexity. Track the cost and availability of features at decision time.
- [ ] Split predictor development and evaluation by scene. Track calibration, rank correlation, action agreement, regret and risk at different verification rates.
- [ ] Verify uncertain or expensive decisions with local branches. Budget a small exploration sample for rejected or random proposals and measure how often it finds missed utility.

**Deliverable if pursued** Predictor comparison and held-out-scene calibration report.  
**Exit** Adopt a predictor only if it yields additional net savings at the declared regret limit. Stage 6 can use the local evaluator directly.

## Stage 6 — Generalization-aware controller

**Question** Do delayed action estimates and separate selection views improve novel-view reconstruction through repeated decisions?

- [ ] Compare native A05-Abs, immediate training-view selection, delayed training-view selection and delayed structural-validation selection with matched candidate pools and resource budgets. Include the full-training-view A05-Abs control and keep conventional ADC as a reference.
- [ ] Compare fixed structural-validation views with rotating or cross-fitted development partitions. Record which cameras each decision uses and reserve the official test views.
- [ ] Measure end-to-end quality, total compute, peak VRAM, committed actions, and repeated selection effects. Charge all branches, selection work, and predictor maintenance if applicable. Compare against native A05-Abs at matched resources and wall time, alongside the equal-update ablation.

**Deliverable** Integrated controller, ablation and view-usage audit.  
**Exit** The controller improves held-out quality at matched resource and compute budgets or maintains quality while using fewer resources. Record the evidence for lookahead and view partitioning separately.

## Stage 7 — Resource-constrained search

**Question** Does redistributing existing capacity improve the quality–resource trade-off?

- [ ] Evaluate $U(a) = G_W(a) - \lambda_t \Delta R(a)$ using Gaussian count first, then measured parameter storage, VRAM and render workload where useful. Log cap binding, realized costs and feasible actions.
- [ ] Compare capacity redistribution with ordinary growth, A05-Abs and MCMC at feasible shared budgets. The roadmap proposes 100k, 250k, 500k, 1M and unrestricted as candidate operating points.
- [ ] Evaluate clone, merge and SH conversion incrementally if they address observed limitations. Verify actual storage or runtime savings for SH conversion. Track post-commit rollback as an optional ablation.

**Deliverable** Quality–resource Pareto curves, operation counts and resource audit.  
**Exit** Identify operating points that improve the measured trade-off or document where extra search cost offsets the gain.

### Proposed research targets

These are planning values from the review. Freeze the denominators, tolerances, and final criteria for each formal comparison in its run manifest.

| Metric | Initial target | Strong result |
| --- | --- | --- |
| Resource-matched full-oracle advantage | Above replay and practical margins | Repeated practical gain on independent development views |
| Local evaluator speedup vs. full oracle | 5× | 10–20× |
| Oracle advantage retained vs. matched control | 80% | 90% or more |
| End-to-end training overhead at matched updates | Under 20% | Under 10% |
| Test PSNR gain at matched resources and wall time | +0.3 dB | +0.5–1.0 dB |
| Gaussian reduction at equivalent quality | 20% | 30–50% |

## Stage 8 — Benchmarks and ablations

**Question** Do the measured gains replicate across scenes, seeds and fair comparisons?

- [ ] Freeze the implementation, dataset splits, primary metrics and evaluation settings. Prioritize Mip-NeRF 360, then Tanks & Temples and Deep Blending where feasible. Treat NeRF Synthetic, DTU, larger scene collections and local LiDAR scans as extensions suited to distinct claims.
- [ ] Include native A05-Abs and standard 3DGS ADC. Assess reproducible implementations from Stage 1, prioritizing the closest controls for the final claimed contribution and hardware setup. Log versions, deviations, and unavailable comparisons.
- [ ] Report separate comparisons at equal optimizer updates, wall time, Gaussian count and model storage. Match hardware and rendering resolution. Track PSNR, SSIM, LPIPS, peak VRAM, FPS, median and p95 latency, action regret and harmful-action rates. Use depth error, Chamfer distance or F-score where independent geometry supports those metrics.
- [ ] Ablate immediate utility, full oracle, local approximation, validation selection, and resource objective. Ablate the predictor, uncertainty checks, extended actions, and rollback where included in the final method. Report paired per-scene results, confidence intervals, failure cases, and matched visual examples with seed variation.

**Deliverable** Benchmark protocol, tables, ablations, figures and failure analysis.  
**Exit** Each paper claim has matched controls, repeat measurements and an explicit scope.

## Stage 9 — Paper and reproducibility

- [ ] Map each supported claim to a result table, figure or artifact. Cover the empirical structural-decision gap, local approximation and end-to-end selection only to the extent supported by results.
- [ ] Include negative findings, test-view history, hardware and timing protocol, and limitations of cross-scene and geometry claims.
- [ ] Package source revision, environment, configurations, split manifests, seeds, evaluation scripts, logs and representative checkpoints. Verify a clean rerun and regenerate paper tables from saved results.

**Deliverable** Manuscript and reproducibility package.  
**Exit** A clean run reproduces the reference result within the declared tolerance, and the manuscript cites the evidence for each claim.

## Experiment log entry template

Use one entry per run or decision. The artifact root for future experiments can follow `results/counterfactualgs/<run-id>/`.

| Field | Fill in |
| --- | --- |
| Date, run ID, stage | |
| Hypothesis and proposed comparison | |
| Status and decision | Planned, started, passed, failed, stopped, or superseded |
| Revision, command, config and environment | |
| Dataset, split and camera hashes, seed and fork state | |
| Treatments, controls, budget and primary metric | |
| Evidence and observed result | Artifact links, measured outcomes, uncertainty and failures |
| Next action or change to protocol | |
