#!/usr/bin/env bash
# Print the results files of a folder so that they can be copied out of a
# job log: first the leaderboard they make, with every file scored again
# from its answers, then each file gzipped and in base64 between two marker
# lines, after a line with its SHA-256 and size.
#
#   print-results.sh DIR [read|recall]
set -euo pipefail
cd "$1"
if [ "${2:-read}" = recall ]; then
  fedspeak-bench recalled --results .
else
  fedspeak-bench leaderboard --results . --recompute
fi
for file in *.json; do
  echo "$(sha256sum < "$file" | cut -d' ' -f1)  $(wc -c < "$file") bytes  $file"
  echo "-----BEGIN $file-----"
  gzip -9 -n < "$file" | base64 -w 76
  echo "-----END $file-----"
done
