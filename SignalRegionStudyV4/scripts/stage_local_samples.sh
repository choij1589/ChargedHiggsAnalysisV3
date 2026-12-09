#!/bin/bash
# Build or verify the local (/d0) cache of the preprocessed samples tree.
#
# Why: interp-signal seed jobs read samples/ in place. Read over the pnfs
# NFS door, every systematic tree opens its own TFile on the same file
# (29 handles per file), and the resulting small random reads stall under
# load (measured 2026-12-09: ~20 kB/s, 3 CPU-min in 61 wall-min). The
# shared backgrounds/data/nonprompt (~12 GB) are what every seed reads,
# so only those are copied; everything else is a per-entry symlink back
# to pnfs.
#
# pnfs is the source of truth. /d0 may be purged at any time: re-run this
# script to rebuild, and run --verify before any campaign. A purged file
# surfaces as FileNotFoundError in the job (fail fast), never silently.
#
# Layout produced under $SRS_SAMPLES_CACHE (mirrors pnfs samples/):
#   {era}/{SR1E2Mu,SR3Mu_lowM,SR3Mu_highM}/<shared>.root   copied (adler32-checked)
#   {era}/{SR1E2Mu,SR3Mu_lowM,SR3Mu_highM}/MHc*.root       symlink -> pnfs
#   {era}/{SR1E2Mu,SR3Mu}/MHc*/                            symlink -> pnfs (ParticleNet dirs)
#   {era}/SR3Mu, {era}/TTZ2E1Mu                            directories of symlinks -> pnfs
# and $SRS_MODULE_DIR/samples -> $SRS_SAMPLES_CACHE.
#
# Usage: ./scripts/stage_local_samples.sh            # stage (idempotent) + verify
#        ./scripts/stage_local_samples.sh --verify   # verify only, exit 1 on any problem
#        [--jobs N]                                  # parallel copies (default 4)
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

VERIFY_ONLY=false
JOBS=4
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) VERIFY_ONLY=true; shift ;;
        --jobs) JOBS="$2"; shift 2 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 1 ;;
    esac
done

SRC="$PNFS_USER_BASE/$SRS_MODULE_NAME/samples"
XRD_SRC="$XROOTD_USER_BASE/$SRS_MODULE_NAME/samples"
XRD_HOST="${XROOTD_USER_BASE%%//store*}"
XRD_PATH_BASE="/store${XROOTD_USER_BASE#*//store}/$SRS_MODULE_NAME/samples"
CACHE="$SRS_SAMPLES_CACHE"
SHARED_CATS=(SR1E2Mu SR3Mu_lowM SR3Mu_highM)

for tool in xrdcp xrdfs xrdadler32; do
    command -v "$tool" > /dev/null || { echo "ERROR: $tool not found" >&2; exit 1; }
done
[[ -d "$SRC" ]] || { echo "ERROR: pnfs samples not found: $SRC" >&2; exit 1; }

# Shared (copied) files: depth-1 .root files of the shared categories that
# are not signal MC (MHc*.root).
list_shared() {
    local era cat
    for era in $(ls "$SRC"); do
        for cat in "${SHARED_CATS[@]}"; do
            [[ -d "$SRC/$era/$cat" ]] || continue
            find "$SRC/$era/$cat" -maxdepth 1 -type f -name '*.root' ! -name 'MHc*' \
                -printf "$era/$cat/%f\n"
        done
    done | sort
}

pnfs_adler32() {
    xrdfs "$XRD_HOST" query checksum "$XRD_PATH_BASE/$1" | awk '{print $2}'
}

verify_one() {
    local rel=$1 local_f="$CACHE/$1"
    if [[ ! -f "$local_f" || -L "$local_f" ]]; then echo "MISSING $rel"; return 1; fi
    local s_src s_loc
    s_src=$(stat -c %s "$SRC/$rel"); s_loc=$(stat -c %s "$local_f")
    if [[ "$s_src" != "$s_loc" ]]; then echo "SIZE $rel pnfs=$s_src local=$s_loc"; return 1; fi
    local c_src c_loc
    c_src=$(pnfs_adler32 "$rel"); c_loc=$(xrdadler32 "$local_f" | awk '{print $1}')
    if [[ -z "$c_src" || "$c_src" != "$c_loc" ]]; then echo "ADLER32 $rel pnfs=$c_src local=$c_loc"; return 1; fi
    echo "OK $rel"
}
export -f verify_one pnfs_adler32
export SRC CACHE XRD_HOST XRD_PATH_BASE

copy_one() {
    local rel=$1
    mkdir -p "$(dirname "$CACHE/$rel")"
    rm -f "$CACHE/$rel.part"
    xrdcp --silent --force --cksum adler32:source "$XRD_SRC/$rel" "$CACHE/$rel.part"
    mv "$CACHE/$rel.part" "$CACHE/$rel"
}
export -f copy_one
export XRD_SRC

link_entry() {  # symlink $CACHE/$1 -> $SRC/$1 unless already correct
    local rel=$1 target="$SRC/$1" dst="$CACHE/$1"
    mkdir -p "$(dirname "$dst")"
    if [[ -L "$dst" && "$(readlink "$dst")" == "$target" ]]; then return; fi
    [[ -e "$dst" || -L "$dst" ]] && { echo "ERROR: refusing to replace $dst" >&2; exit 1; }
    ln -s "$target" "$dst"
}

mapfile -t SHARED < <(list_shared)
echo "Shared files (copied): ${#SHARED[@]}"

if ! $VERIFY_ONLY; then
    mkdir -p "$CACHE"
    # 1. symlinks for everything that is not copied
    for era in $(ls "$SRC"); do
        for cat in $(ls "$SRC/$era"); do
            src_cat="$SRC/$era/$cat"
            [[ -d "$src_cat" ]] || continue
            is_shared=false
            for s in "${SHARED_CATS[@]}"; do [[ "$cat" == "$s" ]] && is_shared=true; done
            for entry in $(ls "$src_cat"); do
                if $is_shared && [[ -f "$src_cat/$entry" && "$entry" == *.root && "$entry" != MHc* ]]; then
                    continue   # copied below
                fi
                link_entry "$era/$cat/$entry"
            done
        done
    done
    # 2. copy shared files that are missing or fail verification
    todo=()
    for rel in "${SHARED[@]}"; do
        verify_one "$rel" > /dev/null 2>&1 || todo+=("$rel")
    done
    echo "To copy: ${#todo[@]}"
    if (( ${#todo[@]} > 0 )); then
        printf '%s\n' "${todo[@]}" | xargs -P "$JOBS" -I{} bash -c 'copy_one "$@"' _ {}
    fi
    # 3. point the module at the cache
    link="$SRS_MODULE_DIR/samples"
    if [[ -L "$link" ]]; then
        [[ "$(readlink "$link")" == "$CACHE" ]] || { rm "$link"; ln -s "$CACHE" "$link"; }
    elif [[ -e "$link" ]]; then
        echo "ERROR: $link exists and is not a symlink" >&2; exit 1
    else
        ln -s "$CACHE" "$link"
    fi
    date -u +"staged %Y-%m-%dT%H:%M:%SZ from $SRC" > "$CACHE/STAGED_FROM"
fi

# 4. verify every copied file (size + adler32 vs dCache) and every symlink
fails=$(printf '%s\n' "${SHARED[@]}" | xargs -P "$JOBS" -I{} bash -c 'verify_one "$@"' _ {} | grep -v '^OK ' || true)
dangling=$(find "$CACHE" -xtype l 2>/dev/null | head -5 || true)
n_ok=$(( ${#SHARED[@]} - $(printf '%s' "$fails" | grep -c . || true) ))
echo "Verified: $n_ok/${#SHARED[@]} copied files match pnfs (size + adler32)"
if [[ -n "$fails" || -n "$dangling" ]]; then
    [[ -n "$fails" ]] && echo "$fails"
    [[ -n "$dangling" ]] && { echo "Dangling symlinks:"; echo "$dangling"; }
    exit 1
fi
echo "Cache OK: $CACHE"
