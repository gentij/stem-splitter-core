#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 CHANGELOG.md VERSION" >&2
  exit 2
fi

awk -v version="$2" '
  {
    heading = "## [" version "]"
    suffix = substr($0, length(heading) + 1)
  }
  index($0, heading) == 1 &&
    (suffix == "" || suffix ~ /^ - [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]$/) {
    matches++
    in_section = 1
    next
  }
  in_section && /^## / {
    in_section = 0
  }
  in_section {
    lines[++line_count] = $0
  }
  END {
    if (matches != 1) {
      exit 1
    }

    first = 1
    while (first <= line_count && lines[first] ~ /^[[:space:]]*$/) {
      first++
    }
    last = line_count
    while (last >= first && lines[last] ~ /^[[:space:]]*$/) {
      last--
    }
    if (first > last) {
      exit 1
    }
    for (i = first; i <= last; i++) {
      print lines[i]
    }
  }
' "$1"
