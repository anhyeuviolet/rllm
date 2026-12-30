"""What keys and values in 4 bits cost the attention blocks of the reference: the measurement of
fp8_kv.py, with the formats of fp4_codec.py beside `fp8-256`.

  fp4_kv.py <long_prompts.json> <out dir> [names]

  fp8-256   the format of the service, as a yardstick. It gave 0.0387
  fp4-16    the largest magnitude of 16 over 6 as the scale: the format `fp4`
  fp4b-16   the best of that scale and the three below it: the format `fp4b`
  fp4w-16   the best of nine, five of them above. No format is built with it
  fp4-32, fp4b-32   the first two with a scale for every 32 values

`nvfp4-16` of fp8_kv.py, which gave 0.142, is `fp4-16` but for groups below 6 * 2^-10 and is left
out. Everything else, the checks and what makes a run BAD among it, is as fp8_kv.py says.

Writes fp4_kv.json and the tables of fp8_table.py as fp4_kv.txt.
"""
import sys
from pathlib import Path

import fp4_codec
import fp8_kv


def schemes(config):
    assert config.head_dim == 256
    return ["fp8-256", *fp4_codec.NAMES]


# What fp8_kv.py looks up when it runs.
fp8_kv.codec, fp8_kv.schemes, fp8_kv.NAME = fp4_codec, schemes, "fp4_kv"

if __name__ == "__main__":
    sys.exit(fp8_kv.main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["long_4k", "long_16k"]))
