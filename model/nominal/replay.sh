#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p banks
python banks.py
python qa.py >qa.log
python validity.py >>qa.log
python stationary_check.py
python nominal.py
python dense.py
python complete.py
python long.py
python refine.py
python bounds.py
python stress.py
bash redraw.sh
