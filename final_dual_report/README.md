# DualRangeGS final university report

Open **DualRangeGS_Final_Report.pdf** for the compiled report. Edit **main.tex** and the chapter files to revise it. The original university sample and previous manuscript remain in the repository's report directory. This package contains the active cover, logo and running template.

The report contains 65 physical A4 pages including the cover and preliminary pages. The six preliminary pages precede 59 Arabic-numbered pages. The body has eight chapters, followed by references and two appendices. The cover retains January 2027, council 18CC, project HK261-DAGD1-578, student ID 2352696 and the supervisor information from the previous university report. Check the date and council against the submission notice.

## Build from the source ZIP

Extract **DualRangeGS_Final_Source.zip** into a directory and run the following command there with Tectonic and Times New Roman installed.

~~~powershell
tectonic main.tex
~~~

The output is main.pdf. The original run archive, Python, a GPU and the project checkout are unnecessary for typesetting. Tectonic may need to download its standard TeX resources on the first build. Use the supplied compiled PDF for printing. A different font or compiler may change the page count.

## Reading and editing the diagrams

Start on PDF page 17 with the three training stages. Page 21 works through one exchange in Room. Pages 22 and 24 show when each update runs and how the two inputs to the feature network differ. Page 28 follows two updates through the training loop. Page 48 separates depth fusion from the camera used to select an edit.

Open **DualRangeGS.drawio** in diagrams.net or draw.io Desktop to edit the eleven diagrams in report order. The labels, groups, shapes and connectors are editable. The photographs, renderings, point cloud, depth maps and mesh views are embedded. The ellipses on the table are editable illustrations of the split rule. They do not identify measured donor positions. The PDF assets are already in **assets/**, so ordinary LaTeX builds require no diagram software.

After editing, export the current page as a cropped PDF to its matching file in **assets/**. In order, the file stems are paths, overview, growth, exchange, pairing, guidance, ranges, projection, cutoff, loop and meshflow. Keep the page IDs intact for batch export. To refresh all eleven figures from the drawing, run these commands from this directory with PyMuPDF, pypdf, and draw.io Desktop available. Supply the local path to the executable.

~~~powershell
python export_diagrams.py "C:\Program Files\draw.io\draw.io.exe"
tectonic main.tex
~~~

The exporter checks each page against its native export before copying the vector PDFs. **illustrations.py** generates measured charts and calls **comparisons.py** for the comparison and edit plates. Its legacy study and feature drawings are unused. **qa/diagram_checks.txt** records the structural validation of the eleven editable drawings.

## Reading the illustrations

- **PDF pages 17–28** follow a Room example. The cloud projects the 112,627 points in the Room COLMAP input into DSCF4667.JPG with the official transformation and intrinsics. The counts at 3,000 come from the official Room growth record. The two photos in Figure 3.6 use active_split.json and camera_order.json at zero-based indices 12,000 and 12,001. The fitting images come from the local Mip-NeRF 360 Room input.
- **Figures 1.2, 3.7 and 3.11** illustrate image comparison with the saved DSCF4667.JPG pair. Brightness represents the mean absolute RGB difference in byte values, multiplied by 12 and capped at 255 before applying Inferno. This illustrates disagreement at a pixel. It is separate from the loss gradient. The 384-pixel example starts at (320, 630). The enlarged block begins at (160, 272) within that crop. The brighter version maps each normalized channel x to (1+x)/2. These are illustrations using saved views, not intermediate training captures. The leaf example compares the nominal and deployment renders of DSCF4683.JPG at (1196, 767), 360 by 270 pixels. The test view did not participate in calibration.
- **PDF pages 41–42** show favorable examples chosen after inspecting the results. For scenes and frames where DRGS leads on PSNR, we screened square patches at ten-pixel intervals with sides rounded from 14% of image height. We ranked each view's strongest reduction in mean absolute RGB error against the better baseline on that crop and chose visually interpretable features. The nine-scene tables retain all results. Run **python comparisons.py** with the archive path to rebuild the selected plates and both CSVs. The script checks the hashes and matches the three reference images byte for byte.
- **PDF pages 48 and 54** distinguish the deployed Room edit from the matched-cutoff comparison. The three sample depth maps use entries 0, 21 and 42 from the deployed DRGS fitting depths. The color scale maps depth times 90 to Viridis, clipped at 255. The selected television crop in the matched study counts the renderer's navy background pixels (RGB 14, 25, 39) in each clean.png. The coverage comparison concerns this crop alone. No FastGS mesh was returned.
- **PDF pages 56–57** use a shared scale for absolute RGB changes in the shaded surface views. The shading map compares before.png with reopen.png. The saved and reopened vertex arrays and rendered panels are checked for equality separately. **evidence/visual_selection.csv** and **evidence/edit_inspections.csv** record zero-based, top-left crop coordinates and local results. Each edit crop uses the archived hit pixel as its center.

## Evidence

All reported benchmark measurements come from the returned **drgs_final_review.zip**. The master archive remains separate because it contains the full training states, photographs, depth records and Blender files. The manuscript uses the reduced 33-task scope, including the six mesh jobs. The older entries in the history block are separate from the final measurements.

- **evidence/** includes the returned comparison data and compact derived tables. The official partition comes from the active manifests. The files quality_cost_five.csv, room_clipping.csv and optimizer_checks.csv record additional calculations for this manuscript.
- **assets/** contains the vector diagrams, plots and image plates used in the report. **rows/** contains editable LaTeX table rows generated from recorded data. **figures/hcmut-logo.png** is the institutional logo.
- **prepare_evidence.py** extracts compact records and the optional 146-image gallery from the master return. The gallery remains in the local working folder. Only the figures required by the manuscript are in the source ZIP.
- **secondary.py** produces the same-scene quality and time comparison, per-camera Room changes and optimizer checks. **illustrations.py** reads the official PNGs, geometry evidence and measured tables. All crops use the same coordinates within a comparison. The Room patch diagram projects recorded vertex coordinates. These programs do not train or render Gaussian models.
- **review.py** checks the compiled document using PyMuPDF and Pillow. **qa_figures.py** and the alignment step in illustrations.py use the local nature-figure audit scripts. The optional figure audit requires those scripts separately. All final figure PDFs are already supplied.

## Optional evidence refresh in the original Windows workspace

Run the following from the report directory with a recent Python installation that has pandas, NumPy, Matplotlib, Pillow, ReportLab and PyMuPDF. Figure regeneration also requires the local nature-figure audit tools. Use the original full archive. The scripts assume the local path shown unless given another one.

~~~powershell
$archive = 'D:\gsplat\drgs_final_review.zip'
New-Item -ItemType Directory -Force build,qa,assets,rows | Out-Null
python prepare_evidence.py $archive
python secondary.py $archive
python illustrations.py $archive
python qa_figures.py
tectonic --outdir build main.tex
python review.py
~~~

## Interpretation

The nine-scene image result uses 246 cameras per method. The timed subset contains Bonsai, Counter, Flowers, Garden and Kitchen. Counting a scene twice because it has two clipping conditions would inflate the number of independent mesh observations. The DRGS mesh parents were separate closeout fits. The first test camera supplied each inspection image and edit ray. Only fitting cameras provided depths for the actual TSDF.

Numerical values in prose and summary tables describe the frozen return. To use another campaign, recheck all fixed text, tables and captions against that campaign.
