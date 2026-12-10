#!/bin/zsh
# Lone continuation on DEV: the three existing scripts on one output dir (OUT, outside the repo), then the table.
# CFG=records/track_breaks_2026-12-10/off.config.yaml reproduces the rule-off run.
set -e
cd "$(dirname "$0")/../.."
O=${OUT:?set OUT}; export CFG=${CFG:-config/default.yaml}
OUT=$O zsh records/track_settle_2026-12-10/run_dev.sh
TRK=$O OUT=$O/reid NAME=new zsh records/reentry_after_uncertain_2026-12-10/run_dev.sh
PYTHONPATH=. ~/SPANA_ELITE_2.0/.venv/bin/python records/track_breaks_2026-12-10/summarise.py --tracks $O --teams $O --target $O/reid
