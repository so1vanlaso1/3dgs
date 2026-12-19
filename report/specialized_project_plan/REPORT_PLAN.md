# Specialized Project report plan

**Improving 3D Gaussian Splatting with Polygon Mesh Extraction for Space Reconstruction and 3D Object Design**

| Cover field | Wording |
|---|---|
| University | Vietnam National University Ho Chi Minh City |
| Institution | Ho Chi Minh City University of Technology |
| Faculty | Faculty of Computer Science and Engineering |
| Course and major | Specialized Project (CO4029) · Computer Science |
| Project and council | HK261-DAGD1-578 · Council 18CC |
| Student | Nguyễn Vũ Long · 2352696 |
| Supervisor | Nguyễn Tuấn Khôi, MSc |
| Place and date | Ho Chi Minh City · January 2027 |

## Editorial decision

Open with a photograph of the Room tabletop and the same tabletop after a saved Blender edit. Ask **can we train a smaller model that preserves the view and still yields a surface we can edit?** The two images give a reader a reason to care about Gaussian count before introducing any equations.

The report should follow one object from photographs to an editable mesh. Use Room to explain the method, the other public scenes to test how consistently the result holds, and the museum capture to expose the limits of image-based evaluation. Make the choice of method the central argument. Return to the tabletop on the last page and state precisely which properties survived.

![Four steps from fixed views through paired training and mesh extraction to a reopened edit](figures/workflow.svg)

*Figure 1.1. Each stage produces an artifact the next stage consumes. The comparison changes the training policy. Both models pass through the same extraction and raw editing procedures.*

[Editable draw.io workflow](figures/workflow.drawio) · [Standalone workflow](figures/workflow.html)

## How the four samples inform the structure

Page numbers below count from the cover of each PDF. The examples inform the organization. The supplied grading sheet determines the priorities.

| Sample and PDF pages | Useful feature | Adaptation for this report |
|---|---|---|
| [HK251 language model project](../../HK251-DADN-LLM.pdf#page=9), 9–11, 26–27, 60–66 | Separates goals and scope, then introduces the system with one overview before describing individual modules. | Put the complete reconstruction path on the second body page. Follow the same order in the implementation chapter. |
| [HK251 medical imaging thesis](../../HK251-DATN-TheTichSoiThan.pdf#page=56), 21–41, 56–59, 60–69 | Compares models and datasets before presenting the pipeline. Evaluates component models and the downstream measurement separately. | Give rendering, surface agreement and edit persistence distinct tests. A plausible image alone cannot certify a measured object. |
| [HK252 language model thesis](../../HK252-DATN-LLM.pdf#page=49), 36–48, 49–65, 66–88 | Places a research gap before each method and follows the method with experiments and a local conclusion. | Pair the growth-policy decision with its threshold and cap experiments. Pair the extraction decision with a depth and topology check. |
| [HK252 Video AI Feed thesis](../../HK252-DATN-VideoAIFeed.pdf#page=68), 47–51, 68–80, 137–156 | Distinguishes requirements, architecture, evaluation, demonstration and limitations. | Give requirements their own chapter and carry the same identifiers into the results. Put the Blender demonstration after quantitative evaluation. |

## Page design and reading order

Use the [department template](../samplereport.tex) for the institutional header, logo, cover rules, numbered headings and footer. Follow the [CO4029 report settings](../final_report/final_report.tex) where the two files differ. Use A4, 12 pt Times New Roman, a 3 cm binding margin and 2 cm on the other sides. The usable width is 16 cm. Set the English title once between the cover rules. Keep only the two personal names in their original spelling. Retain the existing cover month pending confirmation.

**Front matter.** Cover → declaration of individual work and reused software → acknowledgements → English abstract and keywords → contents → list of figures → list of tables → abbreviations. Keep the cover unnumbered. Start Arabic body numbering at the introduction. Use the template's article sections as top-level chapters, with at most two nested heading levels.

**Suggested abstract, 150–200 words.** Spend one sentence on the practical need for a smaller scene representation, one on the comparison, two on measured outcomes, one on the reopened edit and one on unresolved surface accuracy. Define each method before using its short name. Use the four public scenes for the numerical range and identify the local capture separately.

**Proposed body budget.** The 52 pages below are a drafting target. The rubric specifies points, with no page quota.

| Body pages | Chapter | Pages | Question answered at the end |
|---|---|---:|---|
| 1–4 | 1. From a photographed room to an editable object | 4 | What would count as an improvement? |
| 5–8 | 2. Requirements and acceptance tests | 4 | What must the project deliver and how will it be checked? |
| 9–15 | 3. Prior work and open problems | 7 | Which design choices remain unresolved? |
| 16–28 | 4. Alternative solutions and selected method | 13 | Why choose this growth policy and extraction route? |
| 29–35 | 5. Implementation and experimental controls | 7 | Can the comparison be repeated fairly? |
| 36–46 | 6. Results from rendering to editing | 11 | Which claims survive closer inspection? |
| 47–48 | 7. Conclusions and limitations | 2 | What has the project achieved? |
| 49–52 | 8. Next-phase work plan | 4 | Who will resolve the remaining questions, and when? |

Follow Chapter 8 with **References**, then **Appendices A–D**. Keep the grading map, editorial instructions and rehearsal notes in this planning file only.

## Chapter 1 · From a photographed room to an editable object

**1.1 The use case, pp. 1–2.** Show the tabletop and Figure 1.1. A user can inspect a learned scene from a new viewpoint, yet moving the tabletop requires a surface they can select and save. Explain why hundreds of thousands of primitives matter for storage and why a good rendering can conceal an incomplete surface.

**1.2 Objective, p. 3.** Use this sentence verbatim if useful.

> This project evaluates whether changing how 3D Gaussian Splatting allocates new primitives can reduce model size while preserving held-out image quality, then tests whether the resulting depth maps support polygon mesh extraction and a persistent local edit.

**1.3 Scope and contributions, p. 4.** Break the title into three questions. Q1 concerns Gaussian allocation and image quality. Q2 concerns the surface reconstructed from rendered depth. Q3 concerns the edit after reopening. Identify the inherited gsplat renderer, supplied camera models and Blender separately from the implemented policy, comparison procedure, extraction checks and edit verification. Exclude dynamic scenes, manufacturing tolerances and a complete museum replica. End with a one-paragraph chapter guide.

## Chapter 2 · Requirements and acceptance tests

**2.1 Users and inputs, p. 5.** Describe a researcher comparing policies and a designer opening an asset. Specify calibrated static images, recoverable camera poses, a common initialization and a target region for editing. Distinguish the public camera models from the locally prepared RGB-D segment.

**2.2 Functional requirements, pp. 6–7. 2.3 Quality and reproducibility requirements, p. 8.** Use this proposed register. Reconcile it against the signed project brief before submission. The top band requires more than 80% of requirements to be clear and feasible. With eight confirmed requirements, at least seven must meet that standard. Specify all eight. Clarity of a test and success on that test are separate judgments.

| ID | Requirement | Acceptance check | Where to report the evidence |
|---|---|---|---|
| R1 | Prepare a registered scene | Every selected image maps to a camera, with disjoint fitting and evaluation IDs. | §5.1 split table |
| R2 | Train a matched reference and candidate | Verify the initial state, ordered training frames, evaluation hashes and update count within each pair. Flag any mismatch. | §5.2 pair audit |
| R3 | Reduce representation size | Compare final Gaussian counts per pair. Report serialized size separately if claiming storage savings. | §6.1 count table |
| R4 | Preserve view quality | Compare mean evaluation PSNR against B00 per scene. Report SSIM, LPIPS and losing views alongside it. | §§6.1–6.2 |
| R5 | Extract a polygon mesh | Reopen each raw export, verify nonempty faces and valid indices, and count components and boundary edges. | §6.3 mesh inventory |
| R6 | Quantify depth agreement | For the museum pair, use identical valid sensor pixels, state units, report median absolute discrepancy and coverage. | §6.4 support table |
| R7 | Demonstrate an editable asset | Save, close and reopen the file. Compare the evaluated displacement to the commanded vector with a stated numerical tolerance. | §6.5 edit record |
| R8 | Make the public example repeatable | Rebuild Room from the documented inputs and compare split identity, resulting metrics and edit persistence. Record deviations. | §6.6 and Appendix A |

Label R3 and R4 as proposed evaluation criteria for this report. Avoid presenting them as registered thresholds. Give each row a final status of met, partial, failed or unverified, with the supporting artifact.

## Chapter 3 · Prior work and open problems

**3.1 Foundation, pp. 9–10.** Use a single camera sketch to connect a 3D Gaussian, its projected footprint, opacity compositing and the image loss. Explain which quantities are learned. Introduce depth only when the reader needs to understand why a rendered ray can be ambiguous.

**3.2–3.4 Three research problems, pp. 11–14.** Build a comparison around these studies from the [project bibliography](../final_report/references.tex). Give each study a cited method, a limitation relevant to this project and a design implication. Use the original papers for the final citations.

| Problem | Studies to compare | Decision the review should prepare |
|---|---|---|
| Where should a new Gaussian be placed? | Kerbl et al. (2023), 3D Gaussian Splatting, and Ye et al. (2024), AbsGS | Explain gradient cancellation and why changing both the gradient statistic and threshold requires a controlled comparison. |
| How much growth is affordable? | Mallick et al. (2024), Taming 3DGS, alongside the default gsplat strategy documented by Ye et al. (2025) | Distinguish a resource ceiling from the number actually used. Require an event log before attributing gains to ranking. |
| How does a rendered scene become a surface? | Curless and Levoy (1996), volumetric fusion, Guédon and Lepetit (2024), SuGaR, and Huang et al. (2024), 2D Gaussian Splatting | Compare a common depth-fusion stage with approaches that change the representation or training objective. Explain why extraction and geometric validation are separate. |

**3.5 Research gap, p. 15.** Close with the missing comparison in this project. Under the same cameras, update budget and extractor, does a smaller Gaussian model still produce a usable mesh? Identify what each metric will reveal and what it leaves uncertain.

## Chapter 4 · Alternative solutions and selected method

**4.1 Decision criteria, pp. 16–17.** Set the criteria before giving the winning numbers. For a rendering decision, examine count and view quality together. For extraction, prioritize a common interface and inspectable failure modes. For editing, require a reproducible change to saved geometry. Keep a reader-visible distinction between tested alternatives and literature options.

| Option | Benefit | Cost or weakness | Decision |
|---|---|---|---|
| B00 default growth | Provides a reproducible comparator with duplication and splitting | Growth has no explicit count ceiling in this setup | Keep as the reference in every primary pair. |
| Signed gradients with budgeted growth | Tests whether the budgeted policy needs absolute gradients | Opposing contributions can cancel. A high threshold may suppress useful splits. | Retain as a Room mechanism check. |
| A05-Abs with a lower threshold | Admits more candidates and can raise PSNR | Uses more primitives and can exhaust the available slots | Include as the quality-oriented alternative. |
| A05-Abs at the selected threshold | Uses absolute gradients and limits growth while retaining a common renderer | Several settings change together. Ranking matters only under competition. | Use for the primary size–quality comparison. |
| Surface-aware training such as SuGaR | Directly targets surface structure | Changes the learning problem and adds a second explanation for mesh differences | Discuss as a future comparator. No local head-to-head result is claimed. |

**4.2 Reference and candidate, pp. 18–20.** Write the two policies side by side. B00 uses signed projected gradients at 0.0002 and chooses duplication or stochastic splitting by scale. A05-Abs uses absolute gradients at 0.0008, a scheduled ceiling and symmetric child placement along the longest axis. Show the [child placement illustration](../final_report/figures/long_axis.png). Define the residual and edge scores, their normalization, the observation window and shared pruning order from the [method record](../final_report/methodology.tex).

**4.3 What the ceiling actually controls, pp. 21–22.** Let E denote eligible parents, N the current count and C the scheduled ceiling. Each split replaces one parent with two children. Free slots equal max(0, C − N). The number of accepted splits equals min(E, free slots).

![Decision tree for accepting all eligible parents or ranking them under a binding ceiling](figures/allocation.png)

*Figure 4.1. Ranking changes admission only when eligible demand exceeds positive capacity. Both routes end with the same pruning step.* [Edit the Mermaid source](figures/allocation.mmd)

Walk through Room at index 600. The target of 134,180 and live count of 112,627 leave 21,553 slots. All 12,642 eligible parents fit. Pruning 1,897 leaves 123,372. Ask which branch ran. The reader should now see why that event cannot demonstrate a benefit from ranking.

**4.4 Why this operating point, pp. 23–24.** Use the [Room component runs](../final_report/evidence/room_component_rows.tex) and [cap runs](../final_report/evidence/room_cap_rows.tex) in a small decision table. Within the component study, lowering the absolute threshold from 0.0008 to 0.0002 raised PSNR from 30.757 to 31.084 dB and increased count from 452,409 to 699,645. Within the cap study, a 400,000 ceiling gave 30.706 dB at 399,819. Explain why the selected setting is a compromise. For a strict 400,000 limit, recommend the tighter cap. Keep these runs separate from the original 30.737 dB Room pair.

**4.5 From depth to triangles, pp. 25–26.** Compare directly fusing observed sensor depth, fusing model-rendered depth and retraining a surface-aware representation. Only rendered depth gives both public and local models the same downstream test without requiring a sensor at every public camera. Diagram one ray, a truncated signed distance field (TSDF) update and the zero crossing. State camera conventions, masking, grid spacing, truncation, extraction views and how invalid pixels are excluded. Identify holes and disconnected pieces as possible outputs.

**4.6 From triangles to an edit, pp. 27–28.** Contrast an identical raw patch displacement across all arms with cleanup for a specific tabletop. Explain how cleanup can remove artifacts and real structure. Keep original mesh counts, cleaned counts and the Blender file in separate columns. End with the design choice and the test that could overturn it.

## Chapter 5 · Implementation and experimental controls

**5.1 Data provenance, pp. 29–30.** Show one evaluation image per scene, then state the fitting/evaluation counts. Room 272/39, Counter 210/30, Kitchen 244/35, Bonsai 255/37, museum matte 21/3. Explain why three nearby evaluation cameras provide limited evidence of generalization. Identify previously inspected development views.

**5.2 Paired training, pp. 31–32.** Document seed 42, 7,000 updates, batch size one, refinement indices 600–5,900 every 100, reset at 3,000, and ceilings of 700,000 public and 180,000 local. Show how the initialization, frame order and targets were compared. Record hardware per run. Keep equal-update, equal-time and replay results in separate rows.

**5.3 Measurement definitions, pp. 33–34.** State that higher peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) are preferred, while lower perceptual distance (LPIPS) is preferred. Define count reduction as 100 × (1 − candidate/reference). Compute scene PSNR change as candidate mean minus reference mean in dB. Distinguish floating-point trainer metrics from the saved 8-bit view audit. Define shared depth support and its denominator before showing any sensor errors.

**5.4 Reproduction, p. 35.** Trace one pair from input manifest through checkpoint, render, fused mesh and reopened edit. Point to [public reproduction instructions](../final_report/REPRODUCE.md) and the [evidence register](../final_report/EVIDENCE_INDEX.md). Identify which steps need the private capture. Reserve command listings for Appendix A.

## Chapter 6 · Results from rendering to editing

**6.1 Model size and image quality, pp. 36–37.** Start with the graph. Each point represents one paired scene comparison. A point farther right means fewer primitives relative to B00. Height measures the change in image quality. Ask the reader to compare Room with the museum segment before reading the table.

![Room shows the largest PSNR gain. The museum segment shows the largest count reduction and the smallest PSNR gain.](figures/tradeoff.svg)

*Figure 6.1. Change from B00 to A05-Abs after 7,000 updates at seed 42. Circles denote public indoor scenes. The diamond denotes the local RGB-D segment. The dashed line indicates equal mean PSNR. Points describe individual pairs, with no uncertainty estimate across seeds.*

| Scene | B00 count | A05-Abs count | Fewer Gaussians | PSNR change (dB) |
|---|---:|---:|---:|---:|
| Room | 831,326 | 452,485 | 45.57% | +0.739 |
| Counter | 742,755 | 381,228 | 48.67% | +0.210 |
| Kitchen | 1,082,362 | 502,536 | 53.57% | +0.297 |
| Bonsai | 1,020,333 | 463,678 | 54.56% | +0.336 |
| Museum matte | 485,156 | 179,792 | 62.94% | +0.019 |

*Table 6.1. Values come from the two trainer metric records in each archived pair. Differences were calculated before rounding.* [Source archive](../final_report/final_report_supplement.zip) · [Python plot](figures/tradeoff.py) · [Print figure](figures/tradeoff.pdf) · [PNG](figures/tradeoff.png)

**6.2 How stable is the gain, pp. 38–39.** Give the three-seed Room result, +0.674 dB with a sample standard deviation of 0.042 dB, its own row. Explain why three runs on Room cannot estimate variation across buildings. Then use the [Bonsai extremes](../final_report/figures/bonsai_rgb_extremes.jpg). The largest improvement changes one view from 17.48 to 30.79 dB. Removing it leaves −0.023 dB on the remaining 36 saved-image views. Label this a post hoc sensitivity check and retain all views in the primary result. Mention the small Kitchen SSIM decrease and the local LPIPS increase.

**6.3 What happened to the surface, pp. 40–41.** Show the same camera and crop for both raw meshes. Room components fall from 1,241 to 1,162 while Kitchen components rise from 661 to 944. Pair component counts with boundary edges and an image of the affected area. A missing object can reduce the component count. Use the [topology audit](../final_report/evidence/topology_audit.json) to specify how connectivity was measured.

**6.4 Museum case study, pp. 42–43.** Place the [mesh comparison](../final_report/figures/matte_mesh.jpg) beside the [grid sensitivity result](../final_report/figures/matte_grid_discrepancy.png). The most compact relative result in Figure 6.1 also has a larger median absolute sensor discrepancy, rising from 8.38 to 9.47 cm on the original shared mesh support. Show coverage, errors before fusion and errors after fusion. Distinguish disagreement with a sensor from error against an independently surveyed surface. Leave the physical accuracy question open.

**6.5 Can the designer keep the change, pp. 44–45.** Report the ten raw edits that persisted after reopening. Then give the cleaned Room object a separate before-and-after plate.

![Existing project evidence for the tabletop edit](../final_report/figures/tabletop_edit.jpg)

*Figure 6.2. Room tabletop demonstration. The saved edit displaced the selected region by 0.040 normalized scene units. A reopened mesh verifies persistence. Physical dimensions and watertightness remain unresolved.*

**6.6 Acceptance review, p. 46.** Return to R1–R8. Cite a run, table or file for every status. Mark missing index or tolerance checks unverified if their records cannot be recovered. State what the [Room replay](../final_report/evidence/room_pipeline.json) reproduces. End the chapter with one sentence on the strongest result and one on the most important counterexample.

## Chapter 7 · Conclusions and limitations

**7.1 Answers to the opening questions, p. 47.** Answer in the same order as Chapter 1.

1. **Allocation.** Across four public indoor development scenes, the candidate reduced final count by 45.57–54.56% and increased mean PSNR by 0.210–0.739 dB. The size of the gain varied across views.
2. **Reconstruction.** All ten primary models yielded meshes. Topology changed in both directions and the local depth comparison limits any accuracy claim.
3. **Design.** The saved local edits survived reopening. The tabletop provides a concrete example of what a designer can change.

**7.2 Limits, p. 48.** Discuss inspected development views, limited seed replication, only three local evaluation images, incomplete surfaces and the absence of an independent metric reference. State that the Room ceiling admitted every eligible parent at the selected setting. Attribute the primary result to the complete policy. End by identifying the independent measurement needed to verify a dimensioned edit.

## Chapter 8 · Next-phase work plan

**8.1 Deliverables and roles, p. 49.** Propose an eight-week phase starting after approval. Nguyễn Vũ Long owns implementation, measurement, analysis and packaging. Request protocol and final reviews from Nguyễn Tuấn Khôi. Review dates are proposed. Confirm access to a calibrated scene and reference equipment in Week 1.

**8.2 Schedule, pp. 50–51.** Put the work and the decision each output supports side by side.

| Weeks | Owner | Work | Expected output and completion check |
|---|---|---|---|
| 1 | Student with supervisor review | Agree on scene, comparison arms, scale reference and tolerances before running trials. | Versioned protocol with split hashes, error units and pass criteria. |
| 2–3 | Student | Repeat a matched pair on a new scene and log growth events under both loose and binding ceilings. | Per-run manifest, equal-update and equal-time scores, admission counts and a failure register. |
| 4–5 | Student | Measure a static object independently, align the reference and reserve unseen checkpoints. | Reference dimensions, calibration residuals and a held-out alignment check within the agreed tolerance. |
| 6–7 | Student | Extract both meshes with fixed settings. Measure shared-support error, coverage and missing boundaries. | Paired error and coverage tables plus a map of rejected regions. Retain unsuccessful cases. |
| 8 | Student with supervisor review | Apply a dimensioned edit, reopen it, measure the change and repeat the public workflow. | Editable file, commanded and observed displacement, replay record and a decision against the Week 1 criteria. |

**8.3 Risks and fallback, p. 52.** If alignment fails, release the capture diagnostics and withhold physical accuracy claims. If compute is limited, complete both arms of one pair before adding another scene. If the edit survives but misses dimensional tolerance, record persistence and dimensional accuracy as separate outcomes.

## References and appendices

Use the existing numbered bibliography format and cite papers where the design choice first appears. Cite software versions, benchmark releases and local evidence separately. Every figure needs a lead-in sentence, a numbered caption and a sentence interpreting the result. Keep table headings above tables and figure captions below figures. Use short list-of-figures entries and consistent decimal precision.

| Appendix | Material | Reason to keep it here |
|---|---|---|
| A. Reproduction | Environment, commands, input hashes, public replay and private-data boundaries | Keeps Chapter 5 readable while preserving the procedure. |
| B. Detailed evidence | Full per-view tables, camera order, grid sweeps, cap studies, failures and seed summaries | Lets a reviewer audit exceptions and alternative explanations. |
| C. Asset inspection | Blender selection, cleanup sequence, reopening checks and saved-file identifiers | Separates presentation cleanup from the raw comparison. |
| D. Later training studies | [A07 speed study](../../output/pdf/A07/A07_report_with_test.md), if included | C3 at 21,000 updates versus A0 at 30,000 answers a different question. Keep its development timing and official-view quality tables separate. Do not transfer its speed gain to A05-Abs. |

## Grading and defense checklist

Use this page while drafting and rehearsing. Leave it out of the submitted manuscript.

| Criterion | Points | Evidence to have ready for the highest band |
|---|---:|---|
| 1. Objectives | 10 | §1.2 states one feasible objective. §7.1 answers every part of the title. |
| 2. Requirements | 10 | Chapter 2 defines a check for every confirmed requirement. Verify that more than 80% are clear and feasible. §6.6 closes the register. |
| 3. Research overview | 10 | §§3.2–3.4 compare at least three distinct problems and at least three studies. Explain what each changes in the design. |
| 4. Proposed solution | 30 | Chapter 4 compares several feasible routes, explains why the chosen one fits the objective and identifies when an alternative is preferable. Chapter 6 tests those choices. |
| 5. Next phase | 10 | Chapter 8 gives work, dates relative to approval, named responsibilities, deliverables and fallback decisions. |
| 6. Report writing | 10 | Follow the same object through the report. Check every caption, citation, unit, cross-reference, heading and page break in the final PDF. |
| 7. Presentation | 20 | Rehearse the complete explanation below with the actual figures and a timer. Delivery and time management require live practice. |

The base total is **100**. The rubric allows up to **10 bonus points** with a written reason and caps the final score at **100**. A possible reason to document is the independently reproducible public Room workflow with a reopened edit, if the examiner considers it beyond the required scope. Leave scoring to the examiner.

### Suggested ten-minute defense

Scale these times to the assigned slot. Keep the first nine minutes for content and reserve the last minute for delays.

| Elapsed time | Visual | Point to make aloud |
|---|---|---|
| 0:00–0:50 | Tabletop before and after | “Can we keep the view and still change the object?” |
| 0:50–1:40 | Figure 1.1 | Define the three success tests and what the student implemented. |
| 1:40–2:40 | Three research problems | Explain one limitation of each existing approach. |
| 2:40–5:00 | Figure 4.1 and Room event | Calculate the available slots. Explain why ranking sometimes has no effect and when a tighter cap is preferable. |
| 5:00–6:25 | Figure 6.1 and Bonsai crops | Interpret the axes, give the public range and show the influential view. |
| 6:25–7:45 | Museum depth and reopened tabletop | Explain the 1.09 cm increase in discrepancy and show the edit that persisted. |
| 7:45–9:00 | Three answers and next-phase schedule | State the strongest defensible contribution, the unresolved measurement and who will perform it. |
| 9:00–10:00 | Closing image | Hold for delays or finish early. Keep a still image ready if Blender cannot open live. |

**Final rehearsal test.** Explain aloud why a ceiling of 700,000 can yield 452,485 Gaussians, why a positive scene mean can hide regressions, and why a saved edit cannot certify physical dimensions. If an answer needs a new slide, first try pointing to the relevant evidence already on screen.
