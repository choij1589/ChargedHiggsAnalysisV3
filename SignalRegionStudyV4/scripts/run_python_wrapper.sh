#!/bin/bash
# HTCondor wrapper: run a list of shell commands, one per line, from the
# module directory. doThis.sh uses it for every collect/plot step so that no
# ROOT work runs on the login node.
#
# Usage (as a condor executable): run_python_wrapper.sh <command-file>
#   Blank lines and lines starting with '#' are skipped. The first failing
#   command stops the job with its exit code.
#
# Environment: CMSSW + Combine (srs_setup_cmssw) by default. If SRS_PLOT_ENV
# names a conda/micromamba prefix, that python/ROOT is used instead -- the
# committed V10 figure set was drawn with the micromamba Nano env
# (ROOT 6.40), and figures are not portable between ROOT builds
# (CLAUDE.md "Figures are not portable between hosts").
set -euo pipefail

CMD_FILE=${1:?usage: run_python_wrapper.sh <command-file>}

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

if [[ -n "${SRS_PLOT_ENV:-}" ]]; then
    export PATH="$SRS_PLOT_ENV/bin:/usr/bin:/bin"
    export PYTHONPATH="$SRS_REPO_DIR/Common/Tools"
else
    set +u
    srs_setup_cmssw
    set -u
    export PYTHONPATH="$SRS_REPO_DIR/Common/Tools:${PYTHONPATH:-}"
fi
export WORKDIR="$SRS_REPO_DIR"
cd "$SRS_MODULE_DIR"
export PATH="${PWD}/python:${PATH}"
export PYTHONPATH="${PWD}/python:${PYTHONPATH}"

python3 -c "import ROOT; print('ROOT', ROOT.gROOT.GetVersion())"

while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "${line//[[:space:]]/}" || "$line" =~ ^[[:space:]]*# ]] && continue
    echo "=== $(date '+%H:%M:%S') $line"
    bash -c "set -euo pipefail; $line"
done < "$CMD_FILE"
echo "=== all commands finished"
