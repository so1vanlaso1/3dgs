# Improving 3D Gaussian Splatting with Polygon Mesh Extraction for Space Reconstruction and 3D Object Design

Open DualRangeGS.pdf to read the university report. The editable entry point is main.tex. This standalone edition uses the supplied samplereport.tex institutional formatting and a new DRGS manuscript.

## Build

From this folder, run `tectonic main.tex` with Times New Roman installed. The output is main.pdf. The packaged PDF is named DualRangeGS.pdf. The first build may need network access to cache LaTeX packages. All graphics and table inputs are included.

## Verify the measurements

Run `python charts.py` with Matplotlib and Pillow installed, then compile again. This optional step checks development means, image identities, archived deltas and official examples. It regenerates the five plotted charts, numerical comparison tables and gallery. The projection, training loop, phase timeline, intensity comparison, camera split and mesh workflow are editable TikZ diagrams. The saved PNG pairs show the reference on the left.

Chapter 5 compares DRGS with a matched 30,000-update baseline for speed and uses a fresh nine-scene fit for the official quality comparison. Chapter 6 reports ablations and robustness. Appendix A maps the descriptive names to identifiers in the CSV files. The identically named scenes in the two experiments have different training sets. Do not combine their scores.

Dual-Range Gaussian Splatting (DRGS) is the reconstruction pipeline. C3 identifies its final configuration. The mesh illustrations document a separate Room prototype recorded in docs/EXPERIMENT_LOG.md on November 19, 2026. Direct mesh extraction from the final configuration remains to be verified.
