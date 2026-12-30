#!/bin/bash
# The float-weights mutant: `across` in f64 with unrounded weights. Restores the file after.
# mutate_float.sh CRATE DIR: DIR is a scratch folder with a copy of float_across.rs.txt from beside this script. Cut in the
# middle it leaves the mutant in src/resize.rs; the original is then DIR/resize.rs.keep.
set -u
C="$1"
S="$2"
cp "$C/src/resize.rs" "$S/resize.rs.keep"
python -I -c "
import sys, re
p, m = sys.argv[1], open(sys.argv[2], encoding='utf-8').read()
t = open(p, encoding='utf-8').read()
a = t.index('fn across(')
b = t.index('/// One pass along the height')
a = t.rindex('\n', 0, t.rindex('///', 0, a)) + 1
t = t[:a] + m + t[b:]
open(p, 'w', encoding='utf-8', newline='').write(t)
" "$C/src/resize.rs" "$S/float_across.rs.txt"
out=$(cd "$C" && cargo test --offline -j 6 --no-fail-fast -p rllm-image --test reference 2>&1)
cp "$S/resize.rs.keep" "$C/src/resize.rs"
echo "$out" | grep -E "^test .*(FAILED|ok)$|^error" | head -20
echo "$out" | grep -E "differ|resized pixels" | head -5
