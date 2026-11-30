#!/bin/bash
# The board as the probe sees it at fixed postures (README section 2c). Inside the container, from /ws,
# with $ROBOT and $LOAD set.
#
#   ./posture_session.sh [arm angles in deg, default: 0 -25 0 -25 15 0]
#
# Start: the tip ~5 mm above flat board (4-7 mm), nothing within 45 mm in base +x of it (the probe circle is 20 mm
# about a point 20.5 mm from the start along base +x), peg levelled. Per arm angle: the arm moves along the
# self-motion to it 20 mm above the start and back down (internal joint position controller: Enter), then the 4-point probe
# (Enter), and back to the start (joint move). The same board seen with the same slope and height at every arm angle:
# the posture is not the cause. Different slopes and heights, repeating at the same arm angle: it is, and
# fixing the arm angle (the default now) fixes it.
#
# ~5 mm: the posture moves the real tip against the reported one (robot 2026-11-21: ~3 mm lower at arm angle
# -25 than at 0), and the probe's descent finds the board within the 10 mm approach either way.
#
# --lift-tolerance 0.008: joint friction sags the tip 4-5 mm below the target in the probe's sideways moves
# (robot 2026-11-21, z 1000 N/m; 3000 N/m sagged less but a stalled descent then read as contact 0.7 mm above
# the board). After the probe peg_search moves back to the start with the internal joint controller.
#
# --probe-tolerance 0.0005: the plane fit is the measurement here (robot 2026-11-21: at arm angle -25 a point sat
# 56 um off the plane of the 4, over the 50 um default that guards the search against a hole under a point).
#
# PROBE_OPTS: extra peg_search options (default round peg), e.g. "--peg-radius 0.0095".
set -euo pipefail
: "${ROBOT:?set ROBOT to the FCI address}"
: "${LOAD?set LOAD (\"\" for nothing beyond the hand)}"
mkdir -p logs
stamp=$(date +%H%M%S)
angles=("$@")
[ ${#angles[@]} -gt 0 ] || angles=(0 -25 0 -25 15 0)
summary="logs/posture_probe_$stamp.txt"

run=0
for a in "${angles[@]}"; do
  run=$((run + 1))
  log="logs/posture_probe_${stamp}_${run}_psi${a}.csv"  # the run number: an arm angle may repeat
  echo "== arm angle $a deg: $log"
  set +e
  ./build/peg_search "$ROBOT" tilt-slide "$log" $LOAD --approach 0.010 --force-sign -1 --probe-only \
    --lift-tolerance 0.008 --probe-tolerance 0.0005 \
    --probe-radius 0.02 --arm-angle-deg "$a" ${PROBE_OPTS:-} 2>&1 | tee "$log.out"
  code=${PIPESTATUS[0]}
  set -e
  if [ "$code" -ne 0 ]; then
    echo "!! peg_search exit $code at arm angle $a (see its message above); stopping"
    exit "$code"
  fi
  { echo "arm angle $a:"; grep -E "^arm angle|^posture: arm angle now|^probe:" "$log.out"; } >> "$summary"
done
echo
echo "== summary ($summary)"
cat "$summary"
