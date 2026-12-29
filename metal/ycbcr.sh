#!/bin/sh
# metal/src/ycbcr.metallib from ycbcr.metal, after a change of it (the library is in the repository, as the SPIR-V was before 404)
set -e
cd "$(dirname "$0")/src"
xcrun -sdk iphoneos metal -std=metal3.1 -mios-version-min=17.0 ycbcr.metal -o ycbcr.metallib
ls -l ycbcr.metallib
