import sys; sys.path.insert(0, sys.argv[1]); import numpy as np
from avid_model import dp_joint, map_decision, ler_of, XCHECKS, LOGICAL_SUPPORT
LUT=[0x000,0x001,0x020,0x002,0x008,0x009,0x010,0x011,0x100,0x101,0x120,0x102,0x080,0x081,0x110,0x082]
par=lambda c: sum((c>>q)&1 for q in LOGICAL_SUPPORT)%2
d_static=np.array([par(c) for c in LUT])
m=lambda ps,pp,pb: 0.5*(1-(1-2*ps)*(1-2*pp)/(1-2*pb))
def th(sc):
    t=np.full(21,0.004); t[:9]=0.012
    if sc=="correlated_noise": t[4]=.055; t[12]=.075
    if sc=="alias_single_hot_matched": t[4]=.055; t[3]=m(.012,.075,.004)
    if sc=="heldout_multi_pair_12_67": t[1]=t[2]=.042; t[6]=t[7]=.045; t[10]=.078; t[13]=.082
    if sc=="heldout_alias_single_08": t[1]=t[2]=.042; t[6]=t[7]=.045; t[0]=m(.012,.078,.004); t[8]=m(.012,.082,.004)
    return t
print("XCHECKS",XCHECKS,"LOGICAL",LOGICAL_SUPPORT)
for sc in ["correlated_noise","alias_single_hot_matched","heldout_multi_pair_12_67","heldout_alias_single_08"]:
    P=dp_joint(th(sc)); print(f"{sc:28s} static exact {100*ler_of(P,d_static):.2f}%  oracle {100*ler_of(P,map_decision(P)):.2f}%  differs at s={[s for s in range(16) if map_decision(P)[s]!=d_static[s]]}")
