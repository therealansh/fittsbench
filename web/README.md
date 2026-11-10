# FittsBench tapping collector

Collector **2.0.0**, protocol **alternating-attempts-v2**, JSON schema **2**.
A self-contained HTML page with no dependencies or participant-data uploads.
Only `public/` is deployed. Participant exports do not belong in this repository.

## Connect the existing Vercel project

Connect this GitHub repository to the existing `tapping-six` Vercel project
under its Git settings, then deploy the `main` branch. Use:

- Framework preset: **Other**
- Root directory: repository root (leave the default)
- Build command: empty (the repository config disables the build)
- Output directory: **public**
- No environment variables or API keys

The settings are in `vercel.json`. Confirm the deployed page says
**Collector 2.0.0** before inviting anyone. Keep the existing Vercel project
if you want to retain its `tapping-six.vercel.app` address.

## What Ansh should do next

1. Deploy and verify the version label.
2. Run one observed **Equipment / instruction pilot** on a real phone using
   one hand and that hand's thumb, and one seated trackpad pilot. Select Pilot
   explicitly for these equipment checks. Study session is the default.
3. Use anonymous participant codes. Reuse a person's code across devices or
   repeat sessions. Do not enter their name. Confirm consent and calibrate
   against the short edge of a standard card separately on each device.
4. Check that the calibrated line can really match the card. If the scale or
   targets cannot fit, use another device or orientation and recalibrate;
   do not deliberately miscalibrate to get past the check. Record the actual
   orientation, device model, browser and hand used in a separate note.
5. Complete practice. Verify that the participant follows the filled target
   marked TAP and understands that a miss still switches the target. The
   first successful starting tap is not one of the measured attempts.
6. Complete six blocks. Breaks belong before the first tap of each new block.
   Preserve misses and slow attempts. Download each original JSON and send it
   to Ansh along with any observed confusion, interruption or layout issue.
7. Inspect the two pilot exports before choosing the next collection batch.
   Use the default **Study session** for subsequent study collection. Keep all six
   original legacy JSONs; no blanket recollection or relabeling is required.

Phone-size browser emulation cannot verify card calibration or real touch
behavior. Those two physical-device pilots remain required before recruitment.

## Protocol and export

- The same six A/W combinations: 32 or 48 mm distance; 4, 8 or 12 mm width;
  target height 24 mm. Fixed order: A48W8, A32W4, A48W12, A32W12, A48W4, A32W8.
- A successful starting press arms each block. Six practice attempts are
  recorded in `practice_trials`, separately from the 6 x 15 measured attempts.
  Repeated practice rounds are retained and numbered.
- Every measured primary pointerdown advances to the other side, including a
  miss. Wrong-device inputs, secondary touches and non-left clicks are ignored.
- `time_ms` is the difference between successive `performance.now()` readings
  in pointerdown handlers. It is an inter-press interval, not pure movement time.
- Exports preserve starting presses with rendered target bounds, collector and
  protocol versions, pilot/study purpose, viewport data, and interruptions.
- Interruptions are flagged and linked to affected measured intervals; elapsed
  time is never silently shortened. Screen width/zoom changes stop the session
  and allow an incomplete export for review. Nothing is uploaded automatically.
- A high miss rate alone is not an automatic exclusion rule. The app does not
  claim it can distinguish a physical trackpad from a mouse.

Use the **root hci-proj collected-session pipeline** for schema 2 analysis, not
its older core worktree importer. Keep versions and purposes separate; successful
attempts alone cannot repair sequences where the participant stays on one side.

## Local checks

Requires Node.js 18+ for the dependency-free tests:

```sh
node tests/collector.test.cjs
python3 -m http.server 8765 --directory public
```

Open http://localhost:8765. Tests use an isolated synthetic DOM and do not write
participant files. The `--fixture` flag prints a synthetic complete export for
pipeline integration tests; never mix it with research data.
