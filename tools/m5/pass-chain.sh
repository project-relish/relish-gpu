#!/bin/sh
# The render passes that use pipelines matching a name, in log order, from relish-metal's debug log (needs
# /var/local/relish-nmb-debug from boot, and /var/local/relish-nmb-trace while reproducing so the log is not cut at
# 20000 lines): each pass's target (format, size), load action, draw count, scissors, the textures it samples (format,
# size, and which earlier logged pass rendered them) and its pipelines' function names. Read-only, re-runnable; runs on
# the phone.
#   sh pass-chain.sh NAME_PART [PROCESS [LAST_N]]   e.g. sh pass-chain.sh 'downsample_4|glass_background' WindowServer 40
N=${1:-glass_background}
P=${2:-WindowServer}
L=${3:-40}
grep -h "$P\]" /var/local/relish-metal.log | awk -v N="$N" '
function tinfo(id) { return (id in info) ? info[id] : "?" }
/ texture 0x[0-9a-f]*[: ].*format [0-9]+ [0-9]+x[0-9]+/ {
	id=$0; sub(/.* texture /,"",id); sub(/[: ].*/,"",id)
	f=$0; sub(/.*format /,"",f); split(f,a," ")
	kind=($0 ~ /heap texture/) ? "heap" : (($0 ~ /surface buffer/) ? "surface" : (($0 ~ / on buffer /) ? "buffer" : "tex"))
	info[id]=kind " fmt " a[1] " " a[2]
}
/render pipeline 0x/ { id=$0; sub(/.*render pipeline /,"",id); n=id; sub(/ .*/,"",id); sub(/^[^ ]* /,"",n); sub(/:.*/,"",n); name[id]=n }
/replay pass -> / {
	t=$0; sub(/.*replay pass -> /,"",t); ld=t; sub(/ .*/,"",t); sub(/^[^(]*\(/,"",ld); sub(/\).*/,"",ld)
	d=$0; sub(/.*\): /,"",d); sub(/ draws.*/,"",d)
	sc=$0; sub(/.*scissors /,"",sc); sub(/;.*/,"",sc)
	sm=$0; sub(/.*samples /,"",sm); sub(/;.*/,"",sm)
	p=$0; sub(/.*pipelines /,"",p)
	np=split(p,q," "); names=""; hit=0
	for (i=1;i<=np;i++) { nm=(q[i] in name) ? name[q[i]] : q[i]; names=names "\n      " nm; if (nm ~ N) hit=1 }
	if (hit) {
		ts=substr($0,1,12)
		printf "%s pass -> %s [%s] load %s, %s draws, scissors %s\n", ts, t, tinfo(t), ld, d, sc
		ns=split(sm,s," ")
		for (i=1;i<=ns;i++) printf "    samples %s [%s]%s\n", s[i], tinfo(s[i]), (s[i] in wrote) ? " rendered by " wrote[s[i]] : ""
		printf "    pipelines:%s\n", names
	}
	short=(np>0 && (q[np] in name)) ? name[q[np]] : "?"; sub(/.* \/ /,"",short); wrote[t]=short " at " substr($0,1,12)
}' | tail -n $((L * 8))
