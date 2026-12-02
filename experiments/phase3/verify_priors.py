"""Pictures that are correct, not just plausible: a reader can tell by inspection whether depth and mask are right.

Depth panel: the depth map with a colorbar in metres. Radar points are overlaid with the SAME colormap applied to their range. If the depth is correct at a pixel, the radar dot is the same
colour as the depth at that pixel and disappears into the background. If the depth is wrong, the dot pops out and its error (in metres) is readable from the colorbar.

Mask panels: sky, road and building. Radar hits land on each and are counted: sky hits should be 0 (sky has no radar return; any dot there is a mask failure). Road hits should sit in the
vehicle-frame z-range of the ground (-0.5 ... 1 m). Building hits should sit above that.
"""

import numpy as np, cv2
from PIL import Image
from adapters.depth_prior import ImagePriors

z=np.load("outputs/phase3/cp/radar.npz"); pts,off,t=z["pts"],z["off"],z["t"]; it=np.load("outputs/phase3/cp/img_t.npy")
cal="data/ntu4dradlm/calib/"
v={l.split(":")[0]:np.array(l.split(":")[1].split(),float) for l in open(cal+"calib_radar_to_rgb.txt") if ":" in l and not l.startswith("#")}
Rc,Tc=v["R"].reshape(3,3),v["T"]
c={l.split(":")[0]:np.array(l.split(":")[1].split(),float) for l in open(cal+"calib_cam_rgb.txt") if ":" in l}
K=c["K_00"].reshape(3,3); D=c["D_00"][:5]
pr=ImagePriors(focal_px=K[0,0])
MAX=50.0                                                                        # colorbar top in metres; the model cap is 80 and masked out by `valid`

def colorize(x, mask=None):
    v=(255*np.clip(x/MAX,0,1)).astype(np.uint8)
    out=cv2.applyColorMap(v,cv2.COLORMAP_TURBO)
    if mask is not None: out[~mask]=0
    return out

def stamp(im, title, stats):
    cv2.putText(im,title,(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    for k,line in enumerate(stats): cv2.putText(im,line,(10,55+22*k),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2)
    return im

def colorbar(H, W=40):
    bar=np.linspace(MAX,0,H); img=colorize(bar[:,None].repeat(W,1))
    for v in (0,10,20,30,40,50):
        y=int(H*(1-v/MAX)); y=max(10,min(H-5,y)); cv2.putText(img,f"{v}m",(2,y+4),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1)
    return img

def main():
    for i in (100,700,1500):
        im=Image.open(f"outputs/phase3/cp/img/{i:05d}.jpg").convert("RGB"); W,H=im.size
        P=pr(im)
        f=int(np.argmin(abs(t-it[i])))
        X=np.concatenate([pts[off[g]:off[g+1],:3] for g in range(max(f-2,0),min(f+3,len(t)))]).astype(float)
        pc=X@Rc.T+Tc; m=pc[:,2]>3                                              # keep radar points in front of the camera
        uv,_=cv2.projectPoints(pc[m],np.zeros(3),np.zeros(3),K,D); uv=uv[:,0]
        zc=pc[m][:,2]; zv=X[m,2]                                                # camera-frame depth and vehicle-frame z
        ok=(uv[:,0]>=0)&(uv[:,0]<W-1)&(uv[:,1]>=0)&(uv[:,1]<H-1); uv=uv[ok].astype(int); zc=zc[ok]; zv=zv[ok]
        u,v_=uv[:,0],uv[:,1]
        rgb=np.array(im)[...,::-1].copy()

        # DEPTH panel: depth coloured by metres, radar overlaid with the SAME colormap
        base=colorize(P.depth, P.valid)
        depth_panel=base.copy()
        sel_v=P.valid[v_,u] & (zc<MAX)
        pcol=cv2.applyColorMap((255*np.clip(zc[sel_v]/MAX,0,1)).astype(np.uint8),cv2.COLORMAP_TURBO)[:,0]
        for (uu,vv),cc in zip(uv[sel_v],pcol): cv2.circle(depth_panel,(int(uu),int(vv)),2,tuple(int(x) for x in cc),-1,cv2.LINE_AA)
        # paste colorbar on the right
        bar=colorbar(H); depth_panel=np.concatenate([depth_panel,bar],1)
        err=P.depth[v_[sel_v],u[sel_v]]-zc[sel_v]
        hits_in_depth=sel_v.sum()
        stamp(depth_panel,f"depth (metres) + radar overlay (same colormap) - if correct the dots disappear",
              [f"median abs err radar vs depth: {np.median(np.abs(err)):.1f} m   median signed err: {np.median(err):+.1f} m",
               f"radar points within 5 m of depth: {100*np.mean(np.abs(err)<5):.0f}%   within 10 m: {100*np.mean(np.abs(err)<10):.0f}%   n={hits_in_depth}"])

        # MASK panel: sky/road/building, radar overlaid
        mp=rgb.copy()
        mp[P.sky]=(0.4*mp[P.sky]+0.6*np.array([0,128,255])).astype(np.uint8)     # orange
        mp[P.road]=(0.4*mp[P.road]+0.6*np.array([0,255,0])).astype(np.uint8)
        mp[P.building]=(0.4*mp[P.building]+0.6*np.array([0,0,255])).astype(np.uint8)
        in_sky=P.sky[v_,u]; in_road=P.road[v_,u]; in_bld=P.building[v_,u]
        for (uu,vv) in uv[in_sky]: cv2.circle(mp,(int(uu),int(vv)),3,(255,255,255),1,cv2.LINE_AA)
        stamp(mp,f"mask check: sky (orange), road (green), building (red); white circles = radar hits on sky (should be 0)",
              [f"radar on sky {in_sky.sum()}/{len(u)} ({100*in_sky.mean():.1f}%); road {in_road.sum()} (z med {np.median(zv[in_road]):+.1f} m); building {in_bld.sum()} (z med {np.median(zv[in_bld]):+.1f} m)",
               f"vehicle z: road pts in [-0.5, 1] m: {100*np.mean((zv[in_road]>-0.5)&(zv[in_road]<1)):.0f}%; building pts above 0.5 m: {100*np.mean(zv[in_bld]>0.5):.0f}%"])
        cv2.imwrite(f"outputs/phase3/recheck/correct_{i:05d}.jpg", np.concatenate([rgb,depth_panel,mp],1))
        print(f"frame {i}: n_radar={hits_in_depth}  median |err| {np.median(np.abs(err)):.1f} m  within 5 m: {100*np.mean(np.abs(err)<5):.0f}%  within 10 m: {100*np.mean(np.abs(err)<10):.0f}%  |  sky hits {int(in_sky.sum())}  road z med {np.median(zv[in_road]):+.1f} m  building z med {np.median(zv[in_bld]):+.1f} m")

if __name__=="__main__": main()
