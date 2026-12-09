import sys; sys.path.insert(0, sys.argv[1]); import numpy as np
from avid_model import dp_joint, map_decision, ler_of, SIG
def base():
    t=np.full(21,0.004); t[:9]=0.012; return t
m=lambda ps,pp,pb: 0.5*(1-(1-2*ps)*(1-2*pp)/(1-2*pb))
def sc(name):
    t=base()
    if name=="correlated_noise": t[4]=.055; t[9+3]=.075
    elif name=="alias_single_hot": t[4]=.055; t[3]=.075
    elif name=="alias_single_hot_matched": t[4]=.055; t[3]=m(.012,.075,.004)
    elif name=="heldout_multi_pair_12_67": t[1]=t[2]=.042; t[6]=t[7]=.045; t[9+1]=.078; t[9+4]=.082
    elif name=="heldout_alias_single_08": t[1]=t[2]=.042; t[6]=t[7]=.045; t[0]=m(.012,.078,.004); t[8]=m(.012,.082,.004)
    return t
ps=lambda t: dp_joint(t).sum(1)
for a,b in [("correlated_noise","alias_single_hot_matched"),("heldout_multi_pair_12_67","heldout_alias_single_08"),("correlated_noise","alias_single_hot")]:
    print(f"{a} vs {b}: max |P(s) diff| = {np.abs(ps(sc(a))-ps(sc(b))).max():.3e}")
print("Z3 matched rate", m(.012,.075,.004), " Z0", m(.012,.078,.004), " Z8", m(.012,.082,.004))
print("SIG check (first 9 singles):", list(SIG[:9]), " pairs(1,2),(4,5),(6,7):", SIG[9+1], SIG[9+3], SIG[9+4])
