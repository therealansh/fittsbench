> **Public export:** the PDD pickle is included and checksum-inventoried in this
> repository. TouchML raw data is obtained separately with `make touchml` from
> the repository root. Name-like collected participant labels are pseudonymized.
> The source-era notes below describe original acquisition and validation.

# Dataset provenance

Every dataset used by FittsBench is recorded here: where it came from, when it
was obtained, how it was verified, and what is missing. Raw source data is
never edited by hand.

---

## mackenzie1992_table1.csv — present and verified

**Source.** MacKenzie, I. S. (1992). Movement time prediction in
human-computer interfaces. *Proceedings of Graphics Interface '92*, 140-150.
Table 1, page 142: "Data From an Experiment Using a Stylus in a Point-Select
Task". DOI 10.20380/GI1992.17.

**Obtained.** 2026-09-06, transcribed from the published PDF at
https://graphicsinterface.org/wp-content/uploads/gi1992-17.pdf (the scan has no
text layer, so the table was read from the page image and typed in).

**Contents.** 16 conditions. Columns as printed: `A`, `W` (experimental units),
`ID` (bits), `MT` (ms), `Errors` (%), `IP` (bits/s). The table's footnote reads
"experimental units; 1 unit = 8 pixels", which is where `distance_px` and
`width_px` come from. The caption text states each row is the mean of about 470
trials, so `n` is left missing rather than recorded as an exact count.

**Transcription verification.** The paper prints four summary statistics that
the typed rows must reproduce, and they do:

| Quantity | Paper | Recomputed |
|---|---|---|
| mean MT | 645 ms | 645.125 ms |
| SD MT | 243 ms | 243.358 ms |
| mean error | 3.6% | 3.600% |
| SD error | 3.1% | 3.130% |

The printed `ID` column also equals `log2(2A/W)` exactly for all 16 rows, which
confirms both the geometry columns and that the table uses the original Fitts
formulation.

**Published fit.** The paper reports `MT = 53 + 148 ID` with `r = .992`. Gate A
recomputes the unrounded least-squares values from the same rounded rows:

- original Fitts `log2(2A/W)`: `53.725 + 147.850 ID`, r = 0.992111
- Shannon `log2(A/W + 1)`: `81.365 + 172.836 ID`, r = 0.995051

**Units caution.** Geometry is in experimental units, and the paper gives no
display size or resolution, so there is no way to convert to millimetres. This
dataset is presented to models in pixels, and any model requiring physical
millimetres is not applicable to it.

**Licence.** The numbers are facts from a published table, reproduced for
research use with citation.

---

## Pointing Dynamics Dataset — condition metadata and trial indices present

**Source.** Müller, J., Oulasvirta, A., Murray-Smith, R. (2017). Control
theoretic models of pointing. *ACM TOCHI* 24(4), Article 27. DOI
10.1145/3121431. Pixel-to-condition mapping cross-referenced with the OFC4HCI
loader code, https://github.com/fl0fischer/OFC4HCI.

**Contents.** 8 conditions: two target-centre distances (212 mm and 353 mm)
crossed with four nominal Shannon IDs (2, 4, 6, 8), each with both the pixel and
millimetre geometry.

**Verification (Gate B).** Three independent checks, all passing:

1. The declared nominal IDs match `log2(D/W + 1)` to within 0.019 bits.
2. The millimetre and pixel columns imply one consistent display scale, varying
   by 0.094% across conditions (the published mm values are rounded to three
   significant figures).
3. That implied scale is 0.27699 mm/px. The paper's apparatus is a 24-inch 16:9
   display at 1920x1080, whose pixel pitch follows from geometry alone as
   0.276725 mm/px. The two agree to **0.097%**, which independently confirms the
   condition table describes the reported hardware.

### Trial indices: `data/pdd/PD-Dataset.pickle`

**Source.** Shipped in the OFC4HCI repository. Obtained 2026-09-06.
sha256 `9d7e3cc22838828b43f1088407b7d16d28247bcd01c6fbf79077e92dc7f9f347`,
272,611 bytes. Gitignored: it is a downloaded artifact, and this file records
its provenance instead.

The Processed Data link the OFC4HCI README points at
(http://joergmueller.info/controlpointing/) was dead when checked on 2026-09-06
— HTTP 301 to a University of Bayreuth URL returning 404 — so this pickle is
the fallback path, which is the case plan section 12.2 anticipates.

**Contents.** A single pandas DataFrame, 192 rows = 12 participants x 8
conditions x 2 directions. Each row holds parallel arrays of `TrialIdx`, `N0`,
`ndelta`, `N1`, plus `Distance` and `Width` in pixels. The opcodes were
inspected statically before loading: it reconstructs only pandas and numpy
objects.

**Verification (Gate B, trials).** All checked on every run:

| Check | Result |
|---|---|
| participants | 12 (as published) |
| trajectories | 7,732 (exactly the published figure) |
| conditions receiving a human mean | 8 of 8 |
| pixel pairs vs the committed condition table | exact match, both directions |
| `N0 <= ndelta <= N1` | holds for every trial |
| non-positive intervals | none |

**Timing.** The pickle carries processed-data indices and **no timestamps**, so
the sample interval cannot be re-measured from it. One index is 2 ms, inherited
from the paper's 500 Hz preprocessing, and every run records that the time base
was inherited rather than verified locally. That provenance string is in
`pdd.TIME_BASE_PROVENANCE`.

**Generated values.** Plan section 15 forbids carrying any PDD regression as a
constant, so these come from the loader on every run and are reported here only
as a record of what it currently produces:

| Variable | Shannon fit | r | 1000/b |
|---|---|---|---|
| `pdd_click_to_click` | `83.3 + 195.4 ID` | 0.9956 | 5.12 bits/s |
| `pdd_threshold_onset_to_click` | `45.4 + 193.9 ID` | 0.9953 | 5.16 bits/s |

These independently confirm the 500 Hz reading. The earlier local figure of
`41 + 98 ID` corresponds to 1 ms per index, i.e. the 1,000 Hz *hardware* rate;
at the correct 2 ms it doubles to almost exactly the regenerated value. A test
asserts none of these strings appears as a literal anywhere in the package.

---

## splits/anchors_seed518.json — generated, committed, frozen

Pre-registered anchor sets for RQ2, produced by `make splits` with seed 518.
Regenerating this file after any model run would invalidate those runs, because
the anchors determine both what the model was shown and what it was scored on.
`verify_splits` (Gate D) checks nesting and difficulty coverage on every load.

---

## Datasets deliberately excluded

**Henze, Rukzio and Boll (2011).** Excluded from this project. No research
question depends on it.

## Optional TouchML database

**Source.** Official TouchML archive:
`https://www.medien.ifi.lmu.de/touchml/data/TouchML.zip`. Obtained locally on
2026-09-06. Archive sha256:
`42ef8ba4dd575d026f49433324a777f16d3c54dcbfaadc2b2efe2dd93edc668f`.

The archive contains `Dataset/touchesDB.sqlite`, `Dataset/README.txt`, and
`Dataset/TouchML_Database_Structure.txt`. It contains no explicit licence file,
so the archive and database stay local and are gitignored rather than
redistributed. `scripts/fetch_touchml.py` reproduces the download and refuses a
different archive hash.

The audited database contains 153,600 taps, 384 trials, 24 participants, two
sessions, eight task modes, two hand postures, target width/height, touch-down
and touch-up positions, and target positions. This passes the optional schema
gate. It supports a spatial accuracy summary by target type and posture. It is
not treated as a movement-time dataset and is not inserted into the core RQs.
