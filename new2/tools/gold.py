# Gold: polished gold over the whole gun, painted to read as metal under the game's flat lighting:
#  - a baked "studio" reflection from the surface normal (bright sky on top faces, dark horizon band on faces tilted
#    slightly up, warm floor below), so curved parts (handguard, mag ribs, stock) get bright and dark bands like chrome;
#  - bright bevel highlights on real edges, darker gold in crevices (the model's own shading), fine brushed streaks
#    along the gun; colour from a gold ramp (deep amber -> rich gold -> pale highlight), never flat yellow.
# usage: python3 gold.py <gun> <out.png>
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *

RAMP_X = [0.00, 0.30, 0.55, 0.75, 0.92, 1.10]
RAMP_C = [[40, 22, 4], [104, 60, 12], [176, 116, 30], [222, 162, 56], [246, 206, 118], [255, 240, 190]]

def edges(d):
    nrm = d['nrm']; isl = d['isl']; RS = d['RS']
    gn = np.zeros(nrm.shape[:2], np.float32)
    for ax in (0, 1):
        dn = np.abs(np.diff(nrm, axis=ax, append=np.take(nrm, [-1], axis=ax))).sum(-1)
        same = np.diff(isl, axis=ax, append=np.take(isl, [-1], axis=ax)) == 0
        gn = np.maximum(gn, dn*same)
    return np.clip(blur(np.clip((gn - 0.35)*3, 0, 1).astype(np.float32), 0.9*RS)*2.5, 0, 1).ravel()[d['idx']]

def gold(d):
    P, N = d['fP'], d['fN']; n = len(P)
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    nz, nx = nn[:, 2], nn[:, 0]
    # studio reflection by normal: sky / horizon / floor, with a soft side light so the two sides differ a little
    env = np.interp(nz, [-1, -0.45, -0.1, 0.12, 0.32, 0.6, 1], [0.30, 0.40, 0.60, 0.66, 0.32, 0.80, 0.98]).astype(np.float32)
    env += 0.06*np.sign(nx)*np.abs(nx)
    Pn = P3(d, 0.05)
    brushed = fbm3(np.stack([Pn[:, 0]*8, Pn[:, 1]*0.6, Pn[:, 2]*8], 1), 3, 71)     # streaks along the gun
    env += 0.10*(brushed - 0.5)
    S = d['S']; side = np.clip((np.abs(nx) - 0.35)/0.4, 0, 1)                         # polished-panel sweep on the sides
    sweep = np.sin(2*np.pi*(P[:, 1]*1.0 + P[:, 2]*2.2)/(0.30*S) + 1.3)
    env += 0.13*side*np.sign(sweep)*np.abs(sweep)**0.7
    env += 0.05*(fbm3(Pn*1.2, 3, 73) - 0.5)                                            # large soft variation
    e = edges(d)
    env = env + 0.38*e                                        # bright bevels
    det = d['fdet']
    env = env*(0.45 + 0.55*det)                                                         # crevices go deep amber
    col = ramp(np.clip(env, 0, 1.1), RAMP_X, RAMP_C)
    col = col + gloss(d, 0.25)*np.array([1.0, 0.92, 0.7])                               # original hot spots
    return grade(col, 0.86, 0.0)

if __name__ == '__main__':
    gun, out = sys.argv[1], sys.argv[2]
    d = prep(gun)
    finish(d, gold(d), keep_original=False).save(out); print(out)
