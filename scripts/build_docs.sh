#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build the Captum documentation site (Docusaurus v3 + Sphinx API docs).
# Run from the project root: ./scripts/build_docs.sh
#
# Output ends up in website/build/. The Sphinx API reference is rendered
# into website/static/api/ and served at /api/ by Docusaurus.
set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 [-h]

Build Captum documentation (Docusaurus v3 + Sphinx API docs).

  -h   Show this help and exit.

The script always produces a static build under website/build/.
EOF
  exit 1
}

while getopts 'h' flag; do
  case "${flag}" in
    h) usage ;;
    *) usage ;;
  esac
done

cd "$(dirname "$0")/.."

echo "-----------------------------------"
echo "Generating API reference via Sphinx"
echo "-----------------------------------"
(cd sphinx && make html)
python3 scripts/parse_sphinx.py        # → website/static/api/

echo "-----------------------------------"
echo "Converting tutorials to MDX"
echo "-----------------------------------"
python3 scripts/convert_ipynb_to_mdx.py --clean   # → docs/tutorials/

echo "-----------------------------------"
echo "Installing website dependencies"
echo "-----------------------------------"
cd website
yarn install --frozen-lockfile --ignore-scripts

echo "-----------------------------------"
echo "Building static site"
echo "-----------------------------------"
yarn build

echo "-----------------------------------"
echo "Adding trailing-slash redirects"
echo "-----------------------------------"
# Docusaurus 1 also served every docs and API page at <page>/ and
# <page>/index.html. Keep those URLs working with a redirect to <page>, in the
# same format as @docusaurus/plugin-client-redirects.
find build/docs build/api -name '*.html' ! -name index.html | while read -r page; do
  dir="${page%.html}"
  [ -e "${dir}/index.html" ] && continue
  name="$(basename "${dir}")"
  mkdir -p "${dir}"
  cat > "${dir}/index.html" <<EOF
<!DOCTYPE html>
<html>
  <head>
    <meta charset="UTF-8">
    <meta http-equiv="refresh" content="0; url=../${name}">
    <link rel="canonical" href="../${name}" />
  </head>
  <script>
    window.location.href = '../${name}' + window.location.search + window.location.hash;
  </script>
</html>
EOF
done
