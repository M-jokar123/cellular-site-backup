#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p banks
python banks.py
python qa.py >qa.log
python run.py
python extra.py
python transfer.py
python sensitivity.py
python refusal.py
python checks.py >testlog
python figures.py
