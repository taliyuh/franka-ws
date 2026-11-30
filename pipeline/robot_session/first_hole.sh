#!/bin/bash
# First hole with the approximate load: load check in the air, level, spiral from above the board.
# Run inside the container (docker compose run --rm robot), from /ws, with $ROBOT set.
#
#   ./first_hole.sh <clearance_mm: 3|1|0.2|0.03> <cam_x> <cam_y> <cam_z> <mount_kg> [load|search]
#   ./first_hole.sh noload        # TCP check in the air with Desk's end effector only (no --load-mass)
#
# cam_x/y/z: the camera's centre (m) in the FLANGE frame (z along the flange axis toward the
# fingers, x/y as the flange's; measure with a ruler, ~1 cm is enough). mount_kg: the bracket
# and screws holding the camera. The load passed to the robot (beyond Desk's Franka Hand):
#   camera   0.440 kg (Azure Kinect DK spec) at the given centre
#   mount    mount_kg at the camera centre
#   fingers  2 x 0.028 kg (printed V-blocks) on the axis at z 0.12
#   peg      ~0.044 kg at (0, 0.0165, 0.12)
# Steps: load = TCP check in the air (peg >= 5 cm above anything), search = level + spiral
# (guide the tip by hand until it RESTS on the board, over the hole within the spiral radius first).
# A peg_search stop (speed limit, ...) still writes its log: the analyser runs on it anyway.
set -euo pipefail
: "${ROBOT:?set ROBOT to the FCI address}"
mkdir -p logs

run() {  # peg_search, then the analyser on its log even when it stopped
  local log=$3
  set +e; ./build/peg_search "$@"; local code=$?; set -e
  [ $code -eq 0 ] || echo "!! peg_search exit $code (see its message above)"
  python3 analyse_log.py "$log"
}

if [ "${1:-}" = noload ]; then
  echo "== TCP check, Desk end effector only. 'holds' z: + floats (Desk too heavy), - sags (add load)."
  run "$ROBOT" trajectories/tcp_check.csv "logs/tcp_noload_$(date +%H%M%S).csv" --lift-tolerance 0.01
  exit 0
fi
[ $# -ge 5 ] || { sed -n 2,19p "$0"; exit 1; }
clearance=$1; cx=$2; cy=$3; cz=$4; mount=$5; step=${6:-all}
case $clearance in
  3) traj=trajectories/spiral_c3_r5.csv; extra="" ;;
  1) traj=trajectories/spiral_c1_r5.csv; extra="" ;;
  0.2) traj=trajectories/spiral_c0.2_r5.csv; extra="--press 2 --insert-press 6" ;;
  0.03) traj=trajectories/spiral_c0.03_r3.csv; extra="" ;;
  *) echo "clearance must be 3, 1, 0.2 or 0.03 (got $clearance)"; exit 1 ;;
esac

read -r mass com < <(awk -v cx="$cx" -v cy="$cy" -v cz="$cz" -v mount="$mount" 'BEGIN {
  mc = 0.440 + mount; mf = 0.056; mp = 0.044; m = mc + mf + mp
  x = mc * cx / m
  y = (mc * cy + mp * 0.0165) / m
  z = (mc * cz + (mf + mp) * 0.12) / m
  printf "%.3f %.4f %.4f %.4f\n", m, x, y, z }')
load="--load-mass $mass --load-com $com"
echo "load beyond the Franka Hand: $load"
stamp=$(date +%H%M%S)

if [ "$step" = all ] || [ "$step" = load ]; then
  echo "== load check in the air: peg >= 5 cm above anything. Read the 'holds' z offset: |z| < 1 mm is good;"
  echo "   sag (-) -> more mass (1 mm ~ 0.1 kg), float (+) -> less. Rerun with step 'load' until it holds."
  run "$ROBOT" trajectories/tcp_check.csv "logs/tcp_load_$stamp.csv" --lift-tolerance 0.01 $load
fi

if [ "$step" = all ] || [ "$step" = search ]; then
  if [ "$step" = all ]; then
    read -r -p "Guide the tip down until it rests on the board over the hole (within 5 mm), then Enter. "
  fi
  ./build/peg_search "$ROBOT" level "logs/level_$stamp.csv" $load
  echo "== spiral for the ${clearance} mm hole: $traj"
  run "$ROBOT" "$traj" "logs/spiral_c${clearance}_$stamp.csv" $load $extra
fi
