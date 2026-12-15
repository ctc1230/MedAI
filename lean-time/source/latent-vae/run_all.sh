#!/usr/bin/env bash
# Prepare data on cool30. Step 0 (Excel conversion) runs once on a machine with openpyxl,
# then copy its output folder here as ./converted
set -euo pipefail
IN=${IN:-converted}
WORK=${WORK:-work}
CONTROLS=${CONTROLS:-single}   # single | combo | all
python 01_prepare.py --in_dir "$IN" --out_dir "$WORK" --controls "$CONTROLS"
echo "Done. Prepared data in $WORK"
