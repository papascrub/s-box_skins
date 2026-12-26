# Inferno animated: the static Inferno with flames rising (two cross-faded noise layers) and breathing embers.
# usage: python3 anim_inferno.py <outdir> [frames] [size]
import sys, os
sys.path.insert(0, '/home/claude/render')
from ns import *
from inferno import inferno
out = sys.argv[1]; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 12; SZ = int(sys.argv[3]) if len(sys.argv) > 3 else 576
os.makedirs(out, exist_ok=True)
d = prep('m4'); cache = {}   # shared by all frames
for f in range(NF):
    im = finish(d, inferno(d, phase=f/NF, cache=cache), keep_original=False, size=(SZ, SZ))
    im.save(f'{out}/inferno_{f+1:02d}.png'); print(f, flush=True)
