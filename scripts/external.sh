#!/usr/bin/env bash
# Fetch pinned sources without modifying a pre-existing checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external
checkout() {
    local upstream="$1" revision="$2" path="external/${1##*/}"
    if [ ! -e "$path" ]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout "https://github.com/$upstream.git" "$path"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$path" checkout --detach "$revision"
    fi
    if [ "$(git -C "$path" rev-parse HEAD)" != "$revision" ]; then
        echo "Expected $path at $revision. Existing contents left intact." >&2
        exit 1
    fi
}
checkout YijingGuo-June/PanoVGGT 18575370eb6fdf447342a055701193d20cd859e6
checkout cvg/LightGlue eb42fee2d71449efb0aa5c10549752b5d75384d8
checkout vishalsharbidar/SphereGlue 0cd63c73828a296a886de95cbe5b9ecd9ed44e1b
checkout zcq15/gsplat360 0bbba5ec8460132a077153eb9c54a0e34914fc6a
git -C external/gsplat360 submodule update --init --recursive
if [ "${1:-}" = "--training" ]; then
    checkout jdk9405/Wid3R 29eb5f9293864038accce3a7b2b3c54c39fda4ff
fi
