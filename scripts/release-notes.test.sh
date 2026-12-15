#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXTRACTOR="$SCRIPT_DIR/release-notes.sh"
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

cat > "$tmp_dir/CHANGELOG.md" <<'CHANGELOG'
# Changelog

## [1.3.0] - 2026-12-15

### Added
- A release note.

## [1.2.0]
- Older note.
CHANGELOG

expected=$'### Added\n- A release note.'
actual=$("$EXTRACTOR" "$tmp_dir/CHANGELOG.md" 1.3.0)
[[ "$actual" == "$expected" ]]

if "$EXTRACTOR" "$tmp_dir/CHANGELOG.md" 9.9.9 >/dev/null 2>&1; then
  echo "missing heading was accepted" >&2
  exit 1
fi

cat > "$tmp_dir/false-heading.md" <<'CHANGELOG'
# Changelog

## [1x3x0]
- This is not version 1.3.0.
CHANGELOG

if "$EXTRACTOR" "$tmp_dir/false-heading.md" 1.3.0 >/dev/null 2>&1; then
  echo "regex-like false heading was accepted" >&2
  exit 1
fi

cat > "$tmp_dir/empty.md" <<'CHANGELOG'
# Changelog

## [1.3.0] - 2026-12-15

## [1.2.0]
- Older note.
CHANGELOG

if "$EXTRACTOR" "$tmp_dir/empty.md" 1.3.0 >/dev/null 2>&1; then
  echo "empty notes were accepted" >&2
  exit 1
fi

echo "release-notes fixtures passed"
