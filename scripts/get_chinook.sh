#!/usr/bin/env bash
# A second, unrelated database (music store) to show the app works on a database it has never seen.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -L --fail -o data/chinook.sqlite \
  https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite
echo "Saved data/chinook.sqlite"
