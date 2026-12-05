# Battle-Worn v2: the gun's own finish, worn from use. Improves on the 2026-12-04 M4 recipe (skins/m4_styles.py worn):
#  - wear comes from the 3D model: real edges (face-normal changes and bright detail edges of the base texture) and
#    the places hands rub (grip, magazine, handguard/pump, slide, bolt handle, muzzle), not from even speckle noise;
#  - chips are coherent shapes in 3D (same size on every part, continuous across seams) with a thin darker paint rim;
#  - metal parts wear to bare steel (polished where touched), polymer parts scuff lighter grey, wood loses its varnish;
#  - scratches are drawn on the surface in 3D, mostly along the gun; dust settles in crevices and on top faces.
# usage: python3 worn.py <gun> <out.png> [seed]
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from scipy import ndimage
from scipy.spatial import cKDTree

COVER = 9.0   # % of the surface worn through
CONTACT = {   # part groups (or island sets) that hands rub; extra wear there
    'm4': ['grip', 'mag', {3, 21, 7}, {1, 18}],
    'p250': ['handle', 'slide_rear'],
    'mp5': [{4}, 'mag', {2, 10}],
    'shotgun': [{8, 17}, {5, 16}],
    'bolt': [{5}, 'bolt_handle'],
}
POLY = {   # parts that are polymer (scuff, don't show steel)
    'm4': ['grip', 'stock'], 'p250': ['poly'], 'mp5': [{4, 16, 44, 18, 34}, {2, 10}, {15, 17, 19, 33, 39}],
    'shotgun': [{8, 17}, {11, 4}, {5, 16}], 'bolt': [],
}

def gmask(d, g):
    if isinstance(g, set): return np.isin(d['fisl'], list(g))
    if g == 'stock': return np.isin(d['fisl'], [k for k, r in d['inf'].items() if r['front_to_back'] >= 0.79])
    if g == 'handle': return M(d, 'poly') & (d['fzn'] < 0.52) & (d['ft'] > 0.5)
    if g == 'slide_rear': return M(d, 'slide') & (d['ft'] > 0.7)
    if g == 'bolt_handle': return (d['ft'] > 0.42) & (d['ft'] < 0.52) & (d['fzn'] > 0.6) & ~M(d, 'wood')
    return M(d, g)

def worn(d, seed=7, amount=1.0):
    rng = np.random.default_rng(seed)
    gun = d['gun']; P, N = d['fP'], d['fN']; S = d['S']; n = len(P)
    total = sum(r['area_cm2'] for r in d['inf'].values())
    texel = np.sqrt(total/1e4/n)
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    Pn = P3(d, 0.05)
    # --- edges: normal changes between faces (in texture space, inside an island) + bright detail edges
    nrm = d['nrm']; isl = d['isl']; RS = d['RS']
    gn = np.zeros(nrm.shape[:2], np.float32)
    for ax in (0, 1):
        dn = np.abs(np.diff(nrm, axis=ax, append=np.take(nrm, [-1], axis=ax))).sum(-1)
        same = np.diff(isl, axis=ax, append=np.take(isl, [-1], axis=ax)) == 0
        gn = np.maximum(gn, dn*same)
    geo = np.clip(blur(np.clip((gn - 0.45)*3, 0, 1).astype(np.float32), 1.2*RS)*3, 0, 1).ravel()[d['idx']]
    gd = blur(unflat(d, geo), 4*RS).ravel()[d['idx']]
    geo = geo*(1 - 0.75*sstep(0.18, 0.4, gd))            # serrations / ribs: many small edges, wear only the tips
    L = d['L']; hp = (L - blur(L, 3*RS)).ravel()[d['idx']]
    det_e = np.clip((hp - 8)/20, 0, 1)
    dm = unflat(d, det_e); dense = blur(dm, 4*RS).ravel()[d['idx']]
    det_e *= 1 - sstep(0.12, 0.3, dense)                 # serrations / stippling: busy texture, not edges that rub
    border = sstep(0.5, 0.25, blur((isl > 0).astype(np.float32), 1.5*RS).ravel()[d['idx']])   # island rims (not whole thin parts)
    edge = np.clip(np.maximum(geo, det_e*0.7) + 0.3*border, 0, 1)
    pre_poly = edge
    contact = np.zeros(n, np.float32)
    for g in CONTACT.get(gun, []):
        m = gmask(d, g)
        if m.any(): contact = np.maximum(contact, m*sstep(0.35, 0.6, fbm3(Pn*1.3, 2, 501)))
    poly = np.zeros(n, bool)
    for g in POLY.get(gun, []): poly |= gmask(d, g)
    edge = np.where(poly, np.clip(geo + 0.3*border, 0, 1), edge)
    wood = M(d, 'wood') if gun == 'bolt' else np.zeros(n, bool)
    wrap = M(d, 'wrap') if gun == 'bolt' else np.zeros(n, bool)
    if gun == 'bolt':   # cloth strips painted onto the stock texture: low saturation inside the wood parts
        sat = (tex.max(1) - tex.min(1))/np.maximum(tex.mean(1), 1)
        cl = blur(unflat(d, ((sat < 0.5) & wood).astype(np.float32)), 1.5*RS).ravel()[d['idx']] > 0.5
        wrap = wrap | (cl & wood); wood = wood & ~wrap
        edge = np.where(wood, np.clip(geo + 0.3*border, 0, 1), edge)
    # --- chips: coherent 3D shapes, mostly on edges and contact areas
    cn = 0.6*fbm3(Pn*7/max(S, 0.6), 4, 503) + 0.4*fbm3(Pn*16/max(S, 0.6), 3, 504)   # chips of a few mm
    big = fbm3(Pn*2.2, 3, 505)                            # where the gun has seen most use
    score = 0.70*cn + 0.28*edge*(0.6 + 0.8*cn) + 0.06*contact + 0.14*(big - 0.5)
    t0 = np.percentile(score[~d['fsmall']], 100 - COVER*amount)   # same coverage on every gun
    wear = sstep(t0, t0 + 0.03, score)
    wear[wrap] = 0                                        # cloth doesn't chip
    wear[wood] *= 0.6
    rim = sstep(t0 - 0.03, t0, score)*(1 - wear)          # paint edge around a chip
    # --- materials
    base = tex*0.96
    if gun == 'bolt':   # the stock Bolt is already a rough wood gun: give it a dark service finish to wear through
        metal = ~(wood | wrap)
        base[metal] = black_metal(d, (30, 30, 32))[metal]
        base[wood] = tex[wood]*np.array([0.40, 0.33, 0.29], np.float32)              # dark walnut stain
        lw = tex[wrap].mean(1, keepdims=True)
        base[wrap] = lw*np.array([0.47, 0.48, 0.39], np.float32)                     # olive drab cloth
    steel = np.array([104, 103, 99], np.float32)*(0.82 + 0.3*fbm3(Pn*12, 2, 507))[:, None]
    steel *= (1 + 0.22*contact)[:, None]                  # polished where touched
    steel *= (0.55 + 0.45*d['fdet'])[:, None]
    scuff = (tex*0.6 + np.array([74, 74, 72], np.float32)*0.4)*(0.9 + 0.2*fbm3(Pn*10, 2, 509))[:, None]
    rawwood = tex*np.array([1.05, 1.0, 0.95], np.float32)   # stain worn off: the bare wood
    under = np.where(poly[:, None], scuff, np.where(wood[:, None], rawwood, steel))
    under[wrap] = tex[wrap]*0.9                         # frayed cloth shows its original colour
    col = base*(1 - 0.25*rim[:, None])                    # chip rims a touch darker
    col = col*(1 - wear[:, None]) + under*wear[:, None]
    # --- scratches: drawn on the surface in 3D, mostly along the gun
    tree = cKDTree(P)
    sc = np.zeros(n, np.float32)
    nscr = int(total/6*amount)
    lo, hi = np.array(d['lo']), np.array(d['hi'])
    for _ in range(nscr):
        i = rng.integers(n)
        if d['fsmall'][i]: continue
        nn = N[i]/np.linalg.norm(N[i])
        ang = rng.normal(0, 0.35) if rng.random() < 0.7 else rng.uniform(0, np.pi)
        dvec = np.array([0, np.cos(ang), np.sin(ang)]); dvec -= (dvec @ nn)*nn
        if np.linalg.norm(dvec) < 0.2: continue
        dvec /= np.linalg.norm(dvec)
        length = rng.uniform(0.006, 0.025)*S; steps = max(4, int(length/(texel*0.7)))
        bend = rng.normal(0, 0.15)
        pts = []
        p = P[i].copy()
        for k in range(steps):
            p = p + dvec*(length/steps); dvec = dvec + bend*np.cross(nn, dvec)*(1/steps); dvec /= np.linalg.norm(dvec)
            pts.append(p)
        _, js = tree.query(np.array(pts))
        strength = rng.uniform(0.4, 1.0)
        sc[js] = np.maximum(sc[js], strength)
    scm = unflat(d, sc)
    scm = blur(scm, 0.35*RS).ravel()[d['idx']]*1.2
    scr_col = np.where(poly[:, None], np.array([120, 120, 118], np.float32), np.where(wood[:, None], rawwood, steel*1.05))
    scm[wrap] = 0
    a = np.clip(scm, 0, 1)[:, None]*0.45
    col = col*(1 - a) + scr_col*a
    # --- dust and grime: in crevices (dark parts of the base shading) and on top faces
    crev = np.clip((np.percentile(d['fL'], 40) - d['fL'])/40, 0, 1)*0.0 + np.clip(1 - d['fdet'], 0, 1)
    up = np.clip(N[:, 2]/np.maximum(np.linalg.norm(N, axis=1), 1e-6), 0, 1)
    dustn = fbm3(Pn*1.6, 4, 511)
    dust = np.clip(sstep(0.45, 0.75, dustn)*(0.5*up + 0.8*crev), 0, 0.7)*(1 - wear*0.7)
    dustc = np.array([96, 84, 66], np.float32)
    col = col*(1 - dust[:, None]) + dustc*(0.6 + 0.4*d['fdet'][:, None])*dust[:, None]
    return col

if __name__ == '__main__':
    gun, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    d = prep(gun)
    finish(d, worn(d, seed), keep_original=True).save(out); print(out)
