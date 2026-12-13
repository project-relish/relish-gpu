#!/usr/bin/env python3
"""Print a macOS .ips crash report's exception, abort message and the crashing thread's frames (plus any thread that
names relish or NativeAdreno), compactly: python3 tools/m5/ips-frames.py REPORT.ips"""
import json, sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
head, _, body = text.partition("\n")
r = json.loads(body)
images = r.get("usedImages", [])
print("process:", r.get("procName"), "pid", r.get("pid"), "| exception:", json.dumps(r.get("exception")),
      "| termination:", r.get("termination", {}).get("indicator"))
for k in ("asi", "ktriageinfo", "vmSummary"):
    if k in r and k != "vmSummary":
        print(k + ":", json.dumps(r[k])[:600])


def frame(f):
    img = images[f["imageIndex"]] if f.get("imageIndex", -1) < len(images) else {}
    name = img.get("name") or img.get("path", "?").split("/")[-1]
    sym = f.get("symbol", "")
    loc = f.get("symbolLocation", "")
    return f"{name:28} {sym}+{loc}" if sym else f"{name:28} +{f.get('imageOffset', 0):#x}"


for i, t in enumerate(r.get("threads", [])):
    frames = t.get("frames", [])
    named = any("relish" in frame(f).lower() or "nativeadreno" in frame(f).lower() for f in frames)
    if not (t.get("triggered") or named):
        continue
    print(f"\n== thread {i} {t.get('name', '')} {'(crashed)' if t.get('triggered') else ''}")
    for f in frames[:40]:
        print("  ", frame(f))
