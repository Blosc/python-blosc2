#!/usr/bin/env bash
set -eu
for repo in miniexpr c-blosc2; do
  git config --global "url.https://github.com/Blosc/${repo}.git.insteadOf" "https://codeberg.org/Blosc/${repo}.git"
done
