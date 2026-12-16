#!/usr/bin/env bash
set -euo pipefail

package_dir=$(git rev-parse --show-prefix)
current=$(uv version --short)
main=$(git show "origin/main:${package_dir}pyproject.toml" | grep '^version = ' | cut -d'"' -f2)

if [ "$current" != "$main" ]; then
  exit 0
fi

tmp=$(mktemp -d)
trap 'git worktree remove --force "$tmp/main"; rm -rf "$tmp"' EXIT
git worktree add --quiet --detach "$tmp/main" origin/main

uv build --quiet --wheel --out-dir "$tmp/wheel/pr"
(cd "$tmp/main/$package_dir" && uv build --quiet --wheel --out-dir "$tmp/wheel/main")

for side in pr main; do
  uv run --quiet --no-project python -m zipfile -e "$tmp/wheel/$side"/*.whl "$tmp/unpacked/$side"
done

if ! diff --recursive --brief "$tmp/unpacked/main" "$tmp/unpacked/pr"; then
  echo "the package changes, so its version must be bumped from $main"
  exit 1
fi
