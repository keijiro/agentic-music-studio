#!/bin/bash
# Builds the Python bindings of Surge XT with the changes in surgepy.patch, and installs them together with the patches of Surge
# where all songs find them. Needs git, CMake, Ninja, uv and the command line tools of Xcode, and about 600 MB in the end.
set -euo pipefail

VERSION=1.4.2-1         # the same as in src/studio/surge.py
TAG=v1.4.2
COMMIT=3e06b219456d36783dfb8d9a384735d9a1a2d806
TARGET="${STUDIO_HOME:-$HOME/.local/share/agentic-music-studio}/surge/$VERSION"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ -e "$TARGET" ]; then
    echo "Surge XT $VERSION is already in $TARGET. Remove that folder to build it again."
    exit
fi
mkdir -p "$(dirname "$TARGET")"
WORK="$(mktemp -d "$(dirname "$TARGET")/build.XXXXXX")"     # on the same volume, so that the result only has to be renamed
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

echo "== source"
git -c advice.detachedHead=false clone -q --depth 1 --branch "$TAG" https://github.com/surge-synthesizer/surge.git src
[ "$(git -C src rev-parse HEAD)" = "$COMMIT" ] || { echo "$TAG is not the commit that is expected"; exit 1; }
# Everything but the user interface and the plug-in formats
git config -f src/.gitmodules --get-regexp '\.path$' | awk '{print $2}' | grep -vE 'JUCE|clap-juce|melatonin|surge-rs' |
    (cd src && xargs git submodule --quiet update --init --recursive --depth 1 --jobs 8 --)
patch -d src -p1 --quiet < "$HERE/surgepy.patch"

echo "== build"
mkdir install
uv venv --quiet --relocatable --python 3.13 install/venv        # the pybind11 of Surge does not know later versions of Python
uv pip install --quiet --python install/venv/bin/python numpy
PYTHON="$WORK/install/venv/bin/python"
cmake -S src -B out -G Ninja -DCMAKE_BUILD_TYPE=Release -DSURGE_BUILD_PYTHON_BINDINGS=ON -DSURGE_SKIP_JUCE_FOR_RACK=TRUE \
    -DSURGE_BUILD_CLAP=OFF -DSURGE_SKIP_VST3=TRUE -DSURGE_SKIP_ALSA=TRUE -DSURGE_SKIP_STANDALONE=TRUE -DSURGE_BUILD_TESTRUNNER=OFF \
    -DPYTHON_EXECUTABLE="$PYTHON" -DPython_EXECUTABLE="$PYTHON" > build.log 2>&1 &&
    cmake --build out --target surgepy >> build.log 2>&1 || { tail -40 build.log; exit 1; }

echo "== install"
cp out/src/surge-python/surgepy.*.so "$("$PYTHON" -c 'import site; print(site.getsitepackages()[0])')/"
mv src/resources/data install/data
cp src/LICENSE install/LICENSE
SURGE_DATA_HOME="$WORK/install/data" CFFIXED_USER_HOME="$WORK" "$PYTHON" -I -B -c \
    'import surgepy; surgepy.createSurge(48000, 1); print("Surge XT", surgepy.getVersion())'
mv install "$TARGET"
echo "installed in $TARGET"
