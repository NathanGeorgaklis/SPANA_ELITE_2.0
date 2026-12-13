#!/bin/zsh
# Keeper side by kit on DEV: the team run of records/team_uncertain_2026-12-10 on the settle-on tracks.
set -e
cd "$(dirname "$0")/../.."
TRK=${TRK:-~/spana-track-settle-run/on_final} OUT=${OUT:?set OUT} CFG=${CFG:-config/default.yaml} \
  zsh records/team_uncertain_2026-12-10/run_dev.sh
# The DEV run of this record used team.keeper_by_kit: true (the default is false since the demo look).
