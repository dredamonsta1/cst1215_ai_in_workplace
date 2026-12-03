#!/bin/sh
# Copy the real EcoRoute engine into the static site so the browser runs the
# exact code the pytest suite checks. Nothing is translated or edited.
set -eu
cd "$(dirname "$0")/.."
mkdir -p web/engine
cp ecoroute/__init__.py ecoroute/calculator.py ecoroute/regions.json ecoroute/hardware.json web/engine/
echo "Copied engine into web/engine/"
