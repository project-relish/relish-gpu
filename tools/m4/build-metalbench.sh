#!/bin/sh
# Builds tools/m4/metalbench for the phone (macOS 27, arm64e), ad-hoc signed, into out/metalbench.
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$here/out"
xcrun -sdk macosx clang -target arm64e-apple-macos27.0 -fobjc-arc -O2 -Wall -framework Foundation -framework Metal \
	-o "$here/out/metalbench" "$here/tools/m4/metalbench.m"
codesign -f -s - "$here/out/metalbench"
ls -la "$here/out/metalbench"
