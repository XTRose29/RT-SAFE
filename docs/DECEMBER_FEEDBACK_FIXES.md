# December 9 rollout feedback: fixes and history

Reviewed base: `fix/rt-safe-v4` at `810532cf6e6f43653b0104533234dedb8047692c`.
The local checkout matched the remote head when reviewed. The original Hamza
rollout files and videos were not available here; their reported frequencies,
camera appearance, and estimated 30% duration effect have not been independently
recomputed. Tests below use controlled engine responses, not a live UE session.

## Changes to the evaluation contract

New step manifests identify `feedback_protocol_version: audit_20261209_v1`.

- **Final action block:** the last explicit `Action:` block supersedes earlier
  blocks. Its parameter must come from that block and match the action's allowed
  values. An invalid/incomplete final correction is rejected rather than falling
  back to a withdrawn action. Bare waypoint digits and block-local legacy
  `Waypoint:` / `Wait duration:` fields remain supported.
- **Invalid decisions:** retained in the episode `decision_trace` with
  `executed_action: null`, the proposed action, feedback, and observed safety
  events. A rejected static decision still consumes zero simulation time.
- **Blocked contact feedback:** a blocked move with an unchanged nonzero native
  contact field no longer claims no contact. `blocked_with_contact_state` prevents
  saving that pose as a free recovery checkpoint. It does not fabricate a new
  collision or infer a nearby actor's identity. Native counters alone cannot
  distinguish a cumulative total from a continuous overlap.
- **Collision penalty:** preserve the maximum observed action impulse, including
  intermediate samples, when the endpoint read has consumed it. Exclude the
  inference-phase sample. Require a new native collision delta as before; do not
  charge repeated blocked attempts just because the state remains nonzero. All
  current intensity tiers charge **one 6s penalty per action**, not 6s per sampled
  poll or per contact. Repeated identical reads are not summed. Record endpoint
  intensity, selected intensity source, and applied penalty separately. The peak
  is an observed impulse proxy, not a reconstructed sum of distinct impulses;
  different future intensity tiers would require native event identities.
- **Wedge recovery:** require both ten consecutive low-displacement moves and
  at least **10s of simulation time** since the first blocked action began.
  A wait, turn, rejected action, or sufficient movement breaks the streak.
  The time floor is a versioned policy change: ten 0.1s static attempts are no
  longer sufficient. Recovery's 3s exposure, hazard effects, and collision events
  are finalized before recording the current step, evaluating it, or capturing
  its output image. A terminal vehicle impact prevents rollback. Recovery
  contacts are recorded without recursively adding another collision penalty;
  falls retain their existing recovery behavior. Teleport distance is excluded
  from executed movement telemetry.
- **Videos:** read structured fall/oil/water fields. Suppress generic road-contact
  safety banners on legal crossings/sidewalks when legality fields are present;
  retain explicit unsafe occupancy and historical fallback labels. Both renderers
  keep instantaneous decisions with a presentation-only hold (input renderer:
  `1 / --fps`, default 0.5s; annotated renderer: 0.5s). Holds are labeled in the
  image and reported separately from simulated time. Negative/nonfinite timeline
  intervals still fail. The encoding check compares against simulation time plus
  these declared holds, and every original policy-input bundle remains visible.

## History findings

The public repository is not shallow, but its root is the consolidated release
`b0c48aa1e75f299381901555cc460d001bcfdc94`. Attribution to this root means “already
present in the first available snapshot,” not proof of the original authoring
change in any earlier/private repository. Dates below are commit dates (UTC).

| Finding | History and interpretation |
| --- | --- |
| 1. Blocked moves described as no contact | `589f172b8a839314d2867ac3263e076cdcbc466c` (Oct 15) correctly removed proximity-based human/object collision inference, but broadened the feedback from “no building collision” to “no contact” while still looking only at counter deltas. `d001a64dadaa8e78f4fa225643b84d4f8b5ecda2` (Oct 21) reworded it to the current “native category counters” text. The missing persistent-contact distinction survived both changes. Restore neither proximity-based scoring nor repeated-event inflation. |
| 2. Native clock lags wall time | `d001a64` added native-time measurement and changed simulation accounting to use it rather than assuming wall time equals world time. This exposes a discrepancy; it does not establish its cause. No evidence here warrants removing that correction or inventing catch-up simulation. |
| 3. Context construction in planning exposure | Already present at `b0c48aa`: resume before `plan()`, pause after it. This is the existing planning-window contract, not a newly introduced prompt-timing regression. |
| 4. First action/first parameter; missing invalid trace; zero-time video error | All three mechanisms are present at `b0c48aa`. The parser's template-echo workaround selected the first recognized action but independently selected the first parameter. Later safety patches did not introduce that mismatch. |
| 5. Lost collision intensity | `589f172` introduced pre/post-action and intermediate `GetStates` safety polling while leaving the penalty dependent on the later feedback read. With read-consumed impulses this creates the reported loss. `691bec6cec7d376e625b798b019ef6a8bb949c0c` later preserved additional movement polls for hazards, but did not wire their intensity back into penalties. Controlled read-once tests demonstrate the integration defect; live UE read semantics remain to be confirmed. |
| 6. Wedge after ten moves; recovery after recording | Both rules are present at `b0c48aa`. The code comment describes September origins, but those commits are not part of this public history. `fa996975` subsequently fixed attribution for ordinary feedback recovery, leaving the separate wedge path after recording. |
| 7. Missing fall label | Direct regression from `589f172`: feedback changed from “fell” to “A trip hazard contact was detected,” but the input renderer still searched only for “fell.” Generic road occupancy labeling already existed at `b0c48aa`. |
| 8. SPL saturation | Exact-node reference length, tolerant arrival, and the capped SPL formula already coexist at `b0c48aa`. This is a metric/reference-definition mismatch, not evidence of a recent arithmetic regression. |
| 9. Camera height | Actor Z plus a 135cm offset already exists at `b0c48aa`. Later camera fixes preserved a stable actor baseline. The specific task-18 tree occlusion needs the missing native frames and map calibration. |

## Timing, metric, and camera follow-up

The planning window continues to include context construction. New timing fields
state that scope, expose the signed wall-minus-native difference, and split
context construction into geometry/internal diagnostics, traffic context, route
context, and prompt/image assembly. They allow the reported overhead to be
profiled without silently changing static/realtime comparisons. The timer named
`model_inference_wall_seconds` remains the existing backend-reported call time;
it is not a claim about server-only model compute.

This patch does not change SPL, arrival tolerances, or the default camera pose.
Changing any of those without a versioned protocol and native map validation
would change the benchmark. Existing shortest/traveled-distance fields can
quantify SPL saturation; camera manifests already retain the actual input pose.

Do not merge old and new runs into one evaluation condition. Parser decisions,
collision recovery exposure, and wedge behavior can change subsequent scenes
and success rates. Re-rendering videos is possible from old manifests, but
adding six seconds to old result totals does not reconstruct a corrected rollout.

## Validation

`tests/test_feedback_audit_regressions.py` covers corrected/withdrawn action
blocks, consumed and repeated impulses, inference/action separation, persistent
blocked contact, invalid-decision trace completeness, wedge timing and event
ownership, terminal collision during recovery, structured labels, timing
breakdowns, and actual ffmpeg output for zero-time input/annotated videos.

Run with Python 3.12 and the repository's dependency constraints:

```sh
python -m pip install -r requirements-dev.txt -c requirements.lock.txt
python -m pytest -q
```

Frontend release checks use Node 22: `npm ci`, `npm test`, `npm run typecheck`,
and `npm run build` in `website/`. Source hashes in
`benchmark/release_sources.json` are refreshed after changes; the existing
campaign protocol checks remain enabled.

Validated on December 9 with the pinned dependencies: **858 passed, 1 skipped,
498 subtests passed**. Node 22 website tests (13 Node tests and 7 Python tests),
type checking, and the production build passed. ffmpeg encoding checks cover
both mixed-duration and entirely instantaneous input videos, and an
instantaneous annotated video. The initial unconstrained dependency install
exposed two existing retry-test incompatibilities with OpenAI 3.66; using the
repository's locked OpenAI 3.22.1 resolved them without changing retry code.

Native follow-up before a new benchmark release: repeat the task-18 blocked
pedestrian case, task-11 impulse/penalty case, and task-19 wedge recovery under
both static and realtime modes. Verify native clock advancement and event
ownership in manifests and output frames. These native runs are not claimed by
the mock-engine regression suite.

## December 11 native follow-up (stacked on PR #7)

The follow-up uses `live_feedback_20261211_v2`. It addresses the native reports
without guessing collision identities from proximity:

- An unclassified blocked sweep gets at most one 0.1-second native settling
  interval. Continuation requires a natural 0.5–10 cm rise, at most 1 cm lateral
  drift, no new category contact, and a successful sweep to the same requested
  point. A wall or native contact still stops movement. The extra native time
  is recorded. A verified ascent updates the accepted floor height, so a later
  wait does not re-anchor the capsule below the sidewalk.
- Native `MoveTo` and `Rotate_Angle` both reset contact counters. Benchmark
  turns interpolate yaw in place; stationary anchors no longer start a new
  native move. Intermediate counter increments survive a later reset, including
  during forced recovery, while repeated unchanged reads contribute zero.
- Parked `GEN_RT_` scooters within 250 cm of a selected scripted pedestrian
  patrol segment are removed during setup and listed in the motion summary.
  Other obstacles and dynamic scooters remain. Authored scooters are restored
  before the next task applies its own clearance rule. This is a versioned
  scene-setup change applied equally to static and realtime conditions.
- The native dog Blueprint reports `HumanCollision`, including when its actor
  is renamed. This API does not provide contact identities. In episodes with
  spawned robot dogs, feedback, video labels and category metadata therefore
  explicitly say **person or robot dog**. The legacy `human` numeric field is
  retained; separately classified person/dog totals remain unavailable.
- The first concurrent planning window waits for a positive native clock tick
  before calling the planner (two-second timeout). Readiness exposure remains
  part of episode time and passive contact accounting. Separate readiness and
  planning wall/native fields expose residual scheduling gaps; no catch-up
  simulation or assumed wall-time substitution is introduced.
- Runtime and suite manifests share movement/pedestrian policy definitions.
  Wedge metadata now includes the existing ten-move **and** ten-native-second
  requirement and its reset conditions.

History: strict sweep-and-stop entered in `589f172`, explaining why native curb
settling needed an explicit continuation rule. The zero-length stationary
anchor is already present in the first public commit `b0c48aa`; the native
rotation reset was confirmed experimentally. These are not regressions newly
introduced by PR #7. Source history alone cannot date the Blueprint behavior.

`tools/validate_live_feedback.py` reproduces isolated native checks on an owned
RT15 instance (use `--prepare` once). Never target a running campaign. Results
are retained under `validation/live-feedback-20261211/`: three original curb
starts, human/dog sustained contact sequences, five fresh-actor planning
windows with invalid output, the reported scooter obstruction, and ten-blocked-
move recovery. The planning check uses a scripted 250 ms response; it makes no
model/API calls. These controlled checks do not claim an all-map LLM campaign
or separate dog/person contact identification. Existing SPL/arrival definitions
and the default eye-height offset are unchanged.

Use a new run directory for this protocol; old and new runs are different
evaluation conditions. Source-hash campaign guards remain enabled.

The final pinned-dependency Python suite passed: **871 passed, 1 skipped,
498 subtests passed**. This includes camera/turn alignment, reset/transient
contact accounting, recovery ownership, invalid decisions, campaign source
guards, and both video renderers. No frontend source changed in this follow-up.
