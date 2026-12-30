#!/bin/bash
# Breaks one protected thing at a time, runs the tests that should catch it, and restores.
# Usage: mutate.sh <crate dir> <scratch dir>
set -u
C="$1"
S="$2"
mkdir -p "$S/backup"
cp "$C"/src/*.rs "$S/backup/"
run() {
  local name="$1" file="$2" from="$3" to="$4"
  shift 4
  cp "$S/backup/$file" "$C/src/$file"
  if ! grep -qF -- "$from" "$C/src/$file"; then echo "MUTANT $name: pattern not found"; return; fi
  python -I -c "import sys; p=sys.argv[1]; t=open(p,encoding='utf-8').read(); open(p,'w',encoding='utf-8',newline='').write(t.replace(sys.argv[2], sys.argv[3], 1))" "$C/src/$file" "$from" "$to"
  local out
  out=$(cd "$C" && cargo test --offline -j 6 --no-fail-fast -p rllm-image "$@" 2>&1)
  local failed
  failed=$(echo "$out" | grep -E "^test .* FAILED$|^    [a-z_]+$" | sed 's/^ *//' | sort -u | tr '\n' ' ')
  if echo "$out" | grep -q "test result: FAILED"; then
    echo "MUTANT $name: caught by: $failed"
  elif echo "$out" | grep -q "^error"; then
    echo "MUTANT $name: does not build"; echo "$out" | grep -A5 "^error" | head -8
  else
    echo "MUTANT $name: NOT CAUGHT"
  fi
  cp "$S/backup/$file" "$C/src/$file"
}
run "rounding half up" resize.rs "std::cmp::Ordering::Equal => q + (q & 1)," "std::cmp::Ordering::Equal => q + 1," --test reference --test bad_inputs
run "weights of 22 bits (saturate at i16)" resize.rs "let mut bits = 0u32;" "let mut bits = 22u32;" --test reference
run "down before across" resize.rs "let mid: &[u8] = if out_w != width {" "let mid: &[u8] = if false {" --test reference
run "patch order (2x2 group column-major)" patches.rs "let (y0, x0) = ((bh * MERGE + mh) * PATCH, (bw * MERGE + mw) * PATCH);" "let (y0, x0) = ((bh * MERGE + mw) * PATCH, (bw * MERGE + mh) * PATCH);" --test reference
run "BF16 by truncation" patches.rs "((bits + 0x7FFF + lsb) >> 16) as u16" "(bits >> 16) as u16" --test reference
run "CMYK not inverted" jpeg.rs "let (c, mm, y, k) = (255 - p[0], 255 - p[1], 255 - p[2], 255 - p[3]);" "let (c, mm, y, k) = (p[0], p[1], p[2], p[3]);" --test reference --test corpus
run "16-bit grey clipped as Pillow" png.rs "            (_, 16) => (s >> 8) as u8," "            (Mode::I16, 16) => s.min(255) as u8, (_, 16) => (s >> 8) as u8," --test reference
run "no scan limit" jpeg.rs "if d.input_scan_number > MAX_SCANS {" "if d.input_scan_number < 0 {" --test bad_inputs
run "no stop at a short scan" jpeg.rs "if err.msg_code == j::JWRN_HIT_MARKER as std::ffi::c_int {" "if err.msg_code < 0 {" --test bad_inputs --test corpus
run "no EXIF" lib.rs "let (data, width, height) = if orientation != 1 {" "let (data, width, height) = if orientation == 0 {" --test reference --test corpus
run "alpha over black" lib.rs "let t = 255 * (255 - a) + data[i * 4 + c] as u32 * a + 128;" "let t = data[i * 4 + c] as u32 * a + 128;" --test reference --test corpus
cp "$S/backup/"*.rs "$C/src/"
echo MUTATIONS_DONE
