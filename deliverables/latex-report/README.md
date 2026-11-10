# FittsBench LaTeX report

`FittsBench_Project_Report.tex` is the main source. The accompanying `figures/`
and `tables/` files are required. References are embedded in the source; there
is no separate bibliography file.

## Compile

From this directory:

```sh
tectonic FittsBench_Project_Report.tex
```

This command was used to build and check the supplied PDF. Tectonic may download
standard TeX packages on its first run. After caching, `tectonic --only-cached
FittsBench_Project_Report.tex` also works. The source can be uploaded as a ZIP to
Overleaf; select XeLaTeX and this file as the main document. The Overleaf build
has not been independently tested.

## Results and figures

The supplied vector figures and table fragments are generated from the completed
7 November 2026 campaign and its offline audit. They require no API calls to use.
In the full project checkout, regenerate them with:

```sh
.venv/bin/python scripts/build_paper_assets.py
```

`asset_provenance.json` records the hashes of the source result files. Raw
participant recordings, API responses and credentials are not part of this
source package. Rebuilding the PDF uses the supplied assets and does not require
the experiment environment.

The earlier Word report is preserved separately. The original calibration-based
FFitts evaluation remains future work; this paper reports the completed
nominal-width variant as exploratory analysis.
