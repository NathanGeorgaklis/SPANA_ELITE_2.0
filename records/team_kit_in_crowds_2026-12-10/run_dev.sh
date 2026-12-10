#!/bin/zsh
# Partial kit evidence on DEV: the team run of records/team_uncertain_2026-12-10 on the settle-on tracks.
# OUT = output dir outside the repo. CFG=records/team_kit_in_crowds_2026-12-10/off.config.yaml = the rule off.
set -e
cd "$(dirname "$0")/../.."
TRK=${TRK:-~/spana-track-settle-run/on_final} OUT=${OUT:?set OUT} CFG=${CFG:-config/default.yaml} \
  zsh records/team_uncertain_2026-12-10/run_dev.sh
