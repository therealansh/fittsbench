> Public-copy note: the session observations below are retained, but two
> name-like participant labels have been pseudonymized. These copies are not
> byte-identical to the private source exports. See `study/RELEASE.md`.

# Imported collector v2 sessions

Imported on 2026-11-05 from the eleven files explicitly supplied by the user.
Each JSON is a byte-for-byte copy; the six older root-level exports are retained.

- Nine Study sessions: three phone and six trackpad.
- Two Pilot sessions: one phone and one trackpad, previously reviewed.
- The user identified the pilot sessions as their own. Treat P-PJGQPK and
  P-1DOFVN as the same person's phone/trackpad pilot sessions, not two people.
  The raw participant codes remain unchanged. No additional cross-session
  identity matches are asserted here.

Run `make all` from the hci-proj root. It combines these with the original six
into one versioned snapshot: 17 sessions and 1,530 recorded attempts. Practice
is retained separately in the archived JSON payloads, not counted as measured
attempts in trials.csv. The combined file is an archive, not a reason to pool
protocols, pilot/study purposes or devices in a single performance estimate.

The current aggregate tables group by device, posture, collector, protocol and
purpose, so the same person's two pilots remain in separate device groups.
Do not sum per-device participant counts to infer unique people overall.
These exports stay local; they are not part of the deployed collector repository.

The latest three additions contain 90 measured attempts each: P-16BBPE (phone,
16 misses), P-1YSXKR (trackpad, 3 misses), and P-1GJN7I (trackpad, 38 misses).
All three passed export validation and recorded no interruptions. The high miss
rate in P-1GJN7I is flagged by the existing audit; no attempts are removed.
