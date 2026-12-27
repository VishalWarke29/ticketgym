#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p out
python3 -m pytest -q tests
python3 -m ticketgym.run
