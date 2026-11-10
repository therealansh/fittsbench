# Personal-device sessions

Open `web/tapping.html` through the repository's local HTTP server. Complete a
session, download its JSON, and place the unchanged file in this directory.

The page uses six fixed conditions: amplitudes 32 and 48 mm crossed with target
widths 4, 8 and 12 mm, with 15 measured selections per condition. A credit-card
short-edge calibration (53.98 mm) converts CSS pixels to physical millimetres.

For multiple participants, use anonymous codes, collect consent, and ask each
person to send back the downloaded JSON file. Raw session JSON is gitignored;
keep it local and do not publish it with the website. Treat the result as a
small exploratory class-project study rather than a population estimate.

The participant page is self-contained. It can be hosted by itself as a static
site; it does not need the Python package, results, or raw data directories.
