# A07 — Faster Training for 3D Gaussian Splatting

Open A07.pdf to read the university report. The editable entry point is main.tex. This standalone edition uses the supplied samplereport.tex institutional formatting and a new A07 manuscript.

## Build

From this folder, run `tectonic main.tex` with Times New Roman installed. The output is main.pdf. The packaged PDF is named A07.pdf. The first build may need network access to cache LaTeX packages. All graphics and table inputs are included.

## Verify the measurements

Run `python charts.py` with Matplotlib and Pillow installed, then compile again. This optional step checks development means, image identities, archived deltas and official examples. It regenerates the five plotted charts, numerical comparison tables and gallery. The timeline is editable TikZ. The saved PNG pairs show the reference on the left.

The development factor compares C3 with the matched A06 control A0. The official comparison uses the A07 closeout with all nine scenes. The identically named scenes in the two experiments have different training sets. Do not combine their scores.

The repository evidence is in output/pdf/A07_final_bundle.zip and docs/EXPERIMENT_LOG.md under the December 18 closeout. Source data are included for inspection. Training checkpoints and the original dataset are outside this document package.

The cover uses the project code, council and planned submission month from the course records. The descriptive A07 title identifies the subject of this manuscript. Verify the wording against the registered title before submission.
