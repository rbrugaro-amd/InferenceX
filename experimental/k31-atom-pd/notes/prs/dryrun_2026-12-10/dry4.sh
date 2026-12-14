#!/bin/bash
# like dry.sh, but union-resolves conflicts confined to docs/*.md, envs.py (adjacent inserts) and continues;
# prints code-conflict hunks (trimmed) and stops at the first code conflict.
WT=$1; BASE=$2; LABEL=$3; shift 3
G="git -c gc.auto=0 -c user.name=dry -c user.email=dry@x -C $WT"
$G cherry-pick --abort >/dev/null 2>&1; $G reset -q --hard $BASE
echo "=== $LABEL (onto $($G rev-parse --short $BASE))"
for c in "$@"; do
  s=$(git -c gc.auto=0 -C $WT log -1 --format=%s $c | cut -c1-70)
  if $G cherry-pick -x $c >/dev/null 2>&1; then echo "  OK       $c $s"; continue; fi
  U=$($G diff --name-only --diff-filter=U)
  code=""; for f in $U; do case $f in docs/*|*.md|atom/utils/envs.py) ;; *) code="$code $f";; esac; done
  if true; then
    for f in $code; do awk '/^<<<<<<</{p=1;n=0} p{print "        | "$0; n++} /^>>>>>>>/{p=0} n>25{p=0}' $WT/$f | head -40; done
    for f in $OURS_FILES; do case " $U " in *" $f "*) $G checkout --ours -- $f; $G add $f; echo "      (ours: $f)";; esac; done
    for f in $($G diff --name-only --diff-filter=U); do python3 - "$WT/$f" <<'PY'
import sys,re
p=sys.argv[1]; t=open(p).read()
t=re.sub(r'<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n', lambda m: m.group(1)+m.group(2), t, flags=re.S)
open(p,'w').write(t)
PY
    $G add $f; done
    $G -c core.editor=true cherry-pick --continue >/dev/null 2>&1 && echo "  TRIVIAL  $c $s  [union-resolved: $(echo $U)] code:${code:-none}" || { echo "  FAIL-CONT $c"; $G cherry-pick --abort; break; }
  else
    echo "  CONFLICT $c $s"; for f in $U; do echo "      U $f ($(grep -c '^<<<<<<<' $WT/$f) hunks)"; done
    for f in $code; do awk '/^<<<<<<</{p=1;n=0} p{print "        | "$0; n++} /^>>>>>>>/{p=0} n>60{p=0}' $WT/$f | head -80; done
    $G cherry-pick --abort; echo "  (stopped)"; break
  fi
done
echo "  py_compile of changed .py:"; for f in $($G diff --name-only $BASE HEAD -- '*.py'); do [ -f $WT/$f ] && (python3 -m py_compile $WT/$f 2>&1 | head -3 | sed 's/^/      ERR /'); done; echo "  files changed vs base: $($G diff --name-only $BASE HEAD | wc -l)"
echo "  ruff F821/F811/F401/F841 on changed .py:"; ( cd $WT && /shared_nfs/rbrugaro/venvs/lint/bin/ruff check --no-cache --isolated --select F821,F811,F401,F841 $(git -c gc.auto=0 diff --name-only $BASE HEAD -- "*.py") 2>&1 | tail -15 | sed "s/^/      /" )
