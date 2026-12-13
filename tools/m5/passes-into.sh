#!/bin/sh
# Which render pipelines draw into textures of one pixel format, from relish-metal's debug log (needs
# /var/local/relish-nmb-debug): the texture lines give each texture's format and size, the "replay pass ->" lines a
# pass's target and pipelines, the "render pipeline" lines each pipeline's functions. Read-only, re-runnable.
#   sh passes-into.sh FORMAT [PROCESS [MIN_WIDTH]]   e.g. sh passes-into.sh 115 WindowServer 300 (targets at least 300 wide)
F=${1:-115}
P=${2:-WindowServer}
W=${3:-0}
grep -h "$P\]" /var/local/relish-metal.log | awk -v F="$F" -v W="$W" '
/heap texture 0x[0-9a-f]*: format / { id=$0; sub(/.*heap texture /,"",id); sub(/:.*/,"",id); f=$0; sub(/.*format /,"",f); split(f,a," "); if (a[1]==F) { fmt[id]=1; dim[id]=a[2] } }
/texture 0x[0-9a-f]*: D2 format / { id=$0; sub(/.*texture /,"",id); sub(/:.*/,"",id); f=$0; sub(/.*format /,"",f); split(f,a," "); if (a[1]==F) { fmt[id]=1; dim[id]=a[2] } }
/render pipeline 0x/ { id=$0; sub(/.*render pipeline /,"",id); n=id; sub(/ .*/,"",id); sub(/^[^ ]* /,"",n); sub(/:.*/,"",n); name[id]=n }
/replay pass -> / { t=$0; sub(/.*replay pass -> /,"",t); sub(/ .*/,"",t); if ((t in fmt) && (dim[t]+0) >= W+0) { p=$0; sub(/.*pipelines /,"",p); np=split(p,q," "); for (i=1;i<=np;i++) use[dim[t] " " q[i]]++ } }
END { for (k in use) { split(k,b," "); print use[k], b[1], (b[2] in name ? name[b[2]] : b[2]) } }' | sort -rn | head -40
