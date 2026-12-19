# A07 final report, 18 December 2026

Start with A07_report_with_test.pdf or its editable Markdown counterpart. Page 12 contains the final benchmark. The nine-scene table and the 246 individual camera comparisons are in data/official_scenes.csv and data/official_pairs.csv. The final package includes the original review_closeout.zip beside this file. Rebuild the final edition from this directory with the following command.

```powershell
uv run --no-project --with reportlab --with pillow python report.py review_closeout.zip
```

The Calypso instructions below document the completed experiment. No more training is needed. The runner snapshots require the repository at ef374428c30d4e800102e7c2f6d8e2ef612c6d93.

## Historical edition through 4AD

Open A07_report.pdf to read the 11-page report. A07_report.md is an editable text version with tables. The report.py script contains the layout, text and chart definitions. Keep the data directory beside it. It contains selected tables and audit data, plus historical image pairs for the visual comparison. Keep this material local unless you have permission to redistribute the dataset images.

## Rebuild on Windows

From the folder containing this file, run the following with uv and the original Windows Segoe UI fonts. Rebuilding overwrites generated files. Keep manual Markdown edits under a different name.

```powershell
uv run --no-project --with reportlab --with pillow python report.py
```

The optional collect.py script rebuilds the data directory from the original project checkout, using the local results and Downloads archives. It needs the original input files and the repository environment. The delivered data is sufficient to rebuild the report without running collect.py.

## Separate descriptive benchmark

Both 4AC and 4AD retained a null winner. The optional measurement characterizes the original primary C3 at seed 42 with 21,000 updates per scene on the official split. It does not grant a development pass or launch a search. It uses all non-test cameras, so the development checkpoints cannot replace this training. The original Calypso checkout, historical evidence, prepared datasets and both original GPUs are required. Allow space for multiple full training states per scene. Keep official images out of method selection.

```bash
cd ~/3dgs-a07 && git pull --ff-only origin audit && /home/calypso/miniconda3/bin/python -u scripts/run_quality_closeout.py --run
```

The two workers use the original assignments. Bicycle, Room, Stump and Treehill share one GPU. Garden, Counter, Flowers, Kitchen and Bonsai share the other. Repeat the command to resume. Use --score in place of --run to verify and package completed work without training. Logs and the final review_closeout.zip go in results/a07_closeout. The archive includes 27 reference and prediction pairs, scores for all 246 views, summaries, timings, hardware and training receipts. Models stay on Calypso.

Copy the ZIP to Downloads. In this report folder, use the command below.

```powershell
uv run --no-project --with reportlab --with pillow python report.py "$HOME\Downloads\review_closeout.zip"
```

This produces the separate A07_report_with_test PDF and Markdown and two tables, data/official_pairs.csv and data/official_scenes.csv. The importer checks the recipe, target identities, per-view values and aggregate means. The historical A06 and FastGS targets must match. The new benchmark uses different hardware from the local baseline and cannot establish a speed advantage over FastGS.

## Table conventions

- c3_pairs.csv has one adaptive C3 result per scene and seed. Pair seed 42 with the nine-scene summary and keep seeds 43 to 45 separate.
- 4ad_screen.csv contains only the 24 new adaptive endpoints. The full comparisons include derived policy rows and historical controls. Counting each policy as a training job would overcount.
- paired_views.csv contains 345 C3 rows and 492 new adaptive rows. The full audit includes both fixed near-plane scores. A view repeated across seeds or methods remains the same target.
- A0 denotes the A06 training control. Clip uses the fitted near plane. Original denotes the trainer metric. PNG denotes Graphdeco scoring on 8-bit images. LPIPS uses VGG unless indicated.
- Quality_pass applies the strict quality rule. Passed also requires 2x speed. Since 4AC, 2x is advisory. Compare the ratio of mean times and individual speed ratios separately.
- All deltas are method minus reference. Positive PSNR and SSIM and negative LPIPS favor the method. Training seconds charge shared training once per recipe. New updates measure incremental campaign work.
- Earlier tables retain the original protocols and field names. archive_index.csv identifies the 21 review files by SHA-256. The deepest offline checks were on 4AC and 4AD. The bundle omits trained checkpoints, raw datasets and full older archives.

