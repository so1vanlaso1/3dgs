# CO4029 Specialized Project

The main source is report.tex. Compile from this folder with Times New Roman installed and Tectonic available.

```powershell
tectonic report.tex
```

The numbered files contain the eight chapters. The header and footer in template.tex come from the original department template. The cover fields and CO4029 page settings are in report.tex. Figure and table assets are included. The initial build may fetch TeX packages.

The plot in figures/tradeoff.py reads data/primary_metrics.json, an extract of the ten trainer metric records in the original project supplement. The chart can be regenerated with Python and Matplotlib. The allocation diagram has Mermaid source and the workflow has draw.io and SVG sources. The print versions are already included. No figure-generation tools or training data are needed for compilation.

The source package builds the manuscript. The much larger experiment supplement, private inputs, training environment and checkpoints are separate. Appendix A identifies the original evidence and public reconstruction procedure.
