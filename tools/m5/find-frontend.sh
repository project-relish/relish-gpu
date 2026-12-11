#!/bin/sh
# Exports the drivers/AdrenoMetal commit whose sources match a stock plugin build (gpu-build.json's metal_source_sha256),
# so build-m5-plugin.sh relinks that frontend with that build's bridge archive. Read-only on the checkout (git log and
# git archive only). Prints the exported directory (pass it as ADRENOMETAL=...).
#   sh tools/m5/find-frontend.sh [UNIXNU_DIR] [WANT_SHA256]
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
U=${1:-$(cd "$here/../../ios-sweet-latest/work/UniXNU" && pwd)}
AM=$U/drivers/AdrenoMetal
WANT=${2:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["metal_source_sha256"])' \
	"$U/build/adreno-metal-plugin-macos27/NativeAdrenoMetal.bundle/Contents/Resources/gpu-build.json")}
DEST=$here/../build/relish-gpu/adrenometal-$WANT
if [ -d "$DEST" ]; then echo "$DEST"; exit 0; fi
hash_dir() {
	python3 -c '
import hashlib, sys; from pathlib import Path
h = hashlib.sha256(); R = Path(sys.argv[1])
for p in sorted(R.rglob("*")):
    if p.is_file() and ".git" not in p.parts and p.relative_to(R).parts[0] != "tools" and p.suffix in (".h",".mm",".cpp",".rs",".patch"):
        h.update(str(p.relative_to(R)).encode()); h.update(p.read_bytes())
print(h.hexdigest())' "$1"
}
TMP=$(mktemp -d /tmp/find-frontend.XXXXXX)
for c in $(git -C "$AM" log --format=%H -60); do
	rm -rf "$TMP/t" && mkdir "$TMP/t"
	git -C "$AM" archive "$c" | tar -x -C "$TMP/t"
	h=$(hash_dir "$TMP/t")
	echo "  $(git -C "$AM" log -1 --format='%h %cd' --date=short "$c"): $h" >&2
	if [ "$h" = "$WANT" ]; then
		mkdir -p "$(dirname "$DEST")" && mv "$TMP/t" "$DEST" && rm -rf "$TMP"
		echo "$DEST"
		exit 0
	fi
done
rm -rf "$TMP"
echo "find-frontend.sh: no commit of the last 60 matches $WANT" >&2
exit 1
