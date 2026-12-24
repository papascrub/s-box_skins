# registers the hatchet and pick axe with the skin pipeline (skinlib + ns)
import sys; sys.path.insert(0,'/home/claude/render')
import skinlib, ns
skinlib.GUNS['hatchet']=('v_axe.obj','hatchet2x.png','hatchet2x','h'); skinlib.GUNS['pickaxe']=('v_pickaxe_mesh.obj','pickaxe2x.png','pickaxe2x','x')
ns.SCALE['hatchet']=0.8; ns.SCALE['pickaxe']=1.0
