# FittsBench project report

The main file is FittsBench_Project_Report.tex. It uses the two-column ACM
proceedings layout with the sigconf and nonacm options. This is a course
report, so it has no ACM publication or rights information.

## Build

Upload the source ZIP to Overleaf and select XeLaTeX. For a local build
with TeX Live, run the following command in this directory.

    latexmk -xelatex FittsBench_Project_Report.tex

Tectonic also runs the necessary BibTeX and LaTeX passes.

    tectonic FittsBench_Project_Report.tex

Keep references.bib, ACM-Reference-Format.bst and the figures directory
alongside the main file. All tables are editable in the main file.
The supplied PDF was checked with Tectonic and acmart 1.83. It has seven
pages including references. The preamble uses NewTX
math letters only as a fallback for an older installation missing the
Libertine math metrics. Other template versions may paginate differently.

## Figures and data

Figures 1 and 3 and the tapping sequence in Figure 2 use TikZ.
Figure 2 also uses scale.png. Figures 4 and 5 use calibration.pdf and
secondary.pdf. No participant files or API calls are needed to compile.

The values come from the completed 7 November 2026 campaign and its
offline audit. Figure 3 uses the PDD time rows in predictions.csv for
GPT-6.1 Sol, three anchors and prompt v1. Its bars show the mean of
three predictions minus the measured mean. The worked example uses
the first call (f8582b00705c). Tables 3 and 4 average per-call errors
over both prompts in table3_rq2_calibration.csv. The source data are in
experiments/glm-recheck-2026-11-07/results in the full project.

The bibliography uses the supplied public-domain ACM BibTeX style.
