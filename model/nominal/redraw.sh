#!/bin/bash
set -eu
cd "$(dirname "$0")"
python analysis.py > results.txt
python scenarios.py >> results.txt
python visuals.py
python audit.py >> results.txt
