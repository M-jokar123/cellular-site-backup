#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p banks
python banks.py
python all.py >progress
python boundary.py 0 1 2 3
python analyze24.py > summary.txt
python more.py >> summary.txt
