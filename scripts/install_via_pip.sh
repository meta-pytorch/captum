#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -e

PYTORCH_NIGHTLY=false
DEPLOY=false
CHOSEN_TORCH_VERSION=-1
CHOSEN_TRANSFORMERS_VERSION=-1

while getopts 'ndfv:t:' flag; do
  case "${flag}" in
    n) PYTORCH_NIGHTLY=true ;;
    d) DEPLOY=true ;;
    f) FRAMEWORKS=true ;;
    v) CHOSEN_TORCH_VERSION=${OPTARG};;
    t) CHOSEN_TRANSFORMERS_VERSION=${OPTARG};;
    *) echo "usage: $0 [-n] [-d] [-f] [-v version] [-t transformers_version]" >&2
       exit 1 ;;
    esac
  done

# yarn needs terminal info
export TERM=xterm

# Clear cached packages to avoid hash mismatches when caching is enabled.
if pip cache dir >/dev/null 2>&1; then
  pip cache purge
fi

# upgrade pip
pip install --upgrade pip --progress-bar off

# install captum with dev deps
echo "[install_via_pip] pip install captum dev"
pip install -e .[dev] --progress-bar off

echo "[install_via_pip] pip install torch"
# install pytorch nightly if asked for
if [[ $PYTORCH_NIGHTLY == true ]]; then
  pip install --upgrade --pre torch -f https://download.pytorch.org/whl/nightly/cpu/torch_nightly.html --progress-bar off
else
  # If no version is specified, upgrade to the latest release.
  if [[ $CHOSEN_TORCH_VERSION == -1 ]]; then
    pip install --upgrade torch --progress-bar off
  else
    pip install torch=="$CHOSEN_TORCH_VERSION" --progress-bar off
  fi
fi

echo "[install_via_pip] pip install transformers"
# install appropriate transformers version
# If no version is specified, upgrade to the latest release.
if [[ $CHOSEN_TRANSFORMERS_VERSION == -1 ]]; then
  pip install --upgrade transformers --progress-bar off
else
  pip install transformers=="$CHOSEN_TRANSFORMERS_VERSION" --progress-bar off
fi

echo "[install_via_pip] pip install deploy deps"
# install deployment bits if asked for
if [[ $DEPLOY == true ]]; then
  pip install beautifulsoup4 ipython nbconvert==5.6.1 --progress-bar off
fi
