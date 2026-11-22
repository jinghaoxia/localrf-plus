"""Historical mask-free PnP correction, owned and launched by the C++ frontend."""
import os
import struct
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Calibration comes from the frontend, already scaled to the processed images.
calibration_bytes = bytearray()
while len(calibration_bytes) < 25 * 8:
    chunk = os.read(0, 25 * 8 - len(calibration_bytes))
    if not chunk:
        raise RuntimeError("incomplete frontend calibration")
    calibration_bytes.extend(chunk)
calibration = np.frombuffer(calibration_bytes, dtype="=f8")
if calibration.size != 25:
    raise RuntimeError("incomplete frontend calibration")
B = calibration[:16].reshape(4, 4)
Bi = np.linalg.inv(B)
K = calibration[16:].reshape(3, 3)
cv2.setNumThreads(1)

def transform(M, pts):
    return pts @ M[:3,:3].T+M[:3,3]

def errors(M, pts, uv):
    pc=transform(M,pts)
    return np.where(pc[:,2]>.1,np.linalg.norm((pc@K.T)[:,:2]/np.maximum(.1,pc[:,2,None])-uv,axis=1),1e4)

def camera_matrix(r,t):
    m=np.eye(4);m[:3,:3]=cv2.Rodrigues(r)[0];m[:3,3]=t.ravel()
    return m

def hypothesis(pts,uv,idx):
    if len(idx)<6:return None
    ok,r,t,ids=cv2.solvePnPRansac(pts[idx],uv[idx],K,None,iterationsCount=100,
                                  reprojectionError=1.5,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids)<6:return None
    keep=idx[ids.ravel()]
    ok,r,t=cv2.solvePnP(pts[keep],uv[keep],K,None,r,t,True,cv2.SOLVEPNP_ITERATIVE)
    return camera_matrix(r,t) if ok else None

def detect(pts,uv,raw,dt,initialized,frame):
    """Receives previous-camera 3D points, measured pixels, raw relative body pose, dt and fit status."""
    cells=(uv[:,0]//80).astype(int)+8*(uv[:,1]//80).astype(int)
    bins=[np.flatnonzero(cells==k) for k in np.unique(cells)]
    def score(m):
        residual=errors(m,pts,uv)
        ok=residual<=1.5
        counts=np.bincount(cells[ok],minlength=40)
        return int(np.minimum(counts,2).sum()), int((counts>0).sum()),int(ok.sum()),residual
    nominal=Bi@np.linalg.inv(raw)@B
    raw_score,raw_cells,raw_n,raw_err=score(nominal)
    rec=dict(raw_score=raw_score,raw_cells=raw_cells,raw_support=raw_n)
    rng=np.random.default_rng(71)
    best=None;key=(-1,-1,-1)
    for trial in range(17):
        if trial==0:idx=np.arange(len(pts))
        else:
            cap=1 if trial<=8 else 2
            idx=np.sort(np.concatenate([rng.choice(ids,min(cap,len(ids)),replace=False) for ids in bins]))
        m=hypothesis(pts,uv,idx)
        if m is None:continue
        step=B@np.linalg.inv(m)@Bi
        if np.linalg.norm(step[:3,3])>max(.5,2*dt) or Rotation.from_matrix(step[:3,:3]).magnitude()>max(np.deg2rad(15),np.deg2rad(60)*dt):continue
        s,c,n,err=score(m)
        # Spatial evidence first. Break ties by coverage, then inlier residual.
        rank=(s,c,-np.median(err[err<=1.5]) if n else -np.inf)
        if rank>key:key=rank;best=(step,s,c,n,err)
    rec.update(alt_forward=np.nan,alt_left=np.nan,alt_yaw_deg=np.nan,alt_score=0,alt_cells=0,alt_support=0,alarm=False)
    if best is None:return rec,raw_err,np.full(len(pts),np.nan)
    step,s,c,n,err=best
    alarm=(initialized and abs(raw[0,3])<.06 and step[0,3]>.08 and
           n>=10 and c>=6 and s>=raw_score+2)
    rec['_pose']=step
    rec.update(alt_forward=step[0,3],alt_left=step[1,3],alt_yaw_deg=Rotation.from_matrix(step[:3,:3]).as_euler('ZYX',degrees=True)[0],
               alt_score=s,alt_cells=c,alt_support=n,alarm=bool(alarm))
    return rec,raw_err,err

def second_motion(pts,uv,raw_err,raw,dt,initialized,track):
    """Fit a separate motion on large residuals, with two directions of held-out track validation."""
    cells=(uv[:,0]//80).astype(int)+8*(uv[:,1]//80).astype(int)
    outliers=np.flatnonzero(raw_err>3.)
    result=dict(conflict=False,second_forward=np.nan,second_left=np.nan,second_yaw_deg=np.nan,
                residual_candidates=len(outliers),second_support=0,second_cells=0,heldout_support=0,heldout_cells=0)
    if len(outliers)<10 or not initialized or abs(raw[0,3])>=.06:return result,None
    def plausible(mat):
        if mat is None:return None
        step=B@np.linalg.inv(mat)@Bi
        if np.linalg.norm(step[:3,3])>max(.5,2*dt) or Rotation.from_matrix(step[:3,:3]).magnitude()>max(np.deg2rad(15),np.deg2rad(60)*dt):return None
        return step
    mat=hypothesis(pts,uv,outliers);step=plausible(mat)
    if step is None:return result,None
    ids=outliers[errors(mat,pts[outliers],uv[outliers])<=1.5]
    result['_pose']=step
    result.update(second_forward=step[0,3],second_left=step[1,3],
                  second_yaw_deg=Rotation.from_matrix(step[:3,:3]).as_euler('ZYX',degrees=True)[0],
                  second_support=len(ids),second_cells=len(np.unique(cells[ids])))
    # An independent half-fit must explain tracks omitted from that fit; use a fixed split.
    ordered=outliers[np.argsort(track[outliers])]
    folds=np.random.default_rng(71).permutation(ordered)
    valid=[]
    for train,test in [(folds[::2],folds[1::2]),(folds[1::2],folds[::2])]:
        m=hypothesis(pts,uv,train);half=plausible(m)
        if half is None or half[0,3]<=.08 or abs(half[0,3]-step[0,3])>.06:continue
        valid.extend(test[errors(m,pts[test],uv[test])<=1.5])
    result.update(heldout_support=len(valid),heldout_cells=len(np.unique(cells[np.array(valid,dtype=int)])))
    result['conflict']=bool(step[0,3]>.08 and len(ids)>=10 and result['second_cells']>=5
                            and len(valid)>=4 and result['heldout_cells']>=3)
    return result,errors(mat,pts,uv)

def serve(read_fd,write_fd):
    with os.fdopen(read_fd,'rb') as f, os.fdopen(write_fd,'wb') as reply:
        while header:=f.read(8):
            n, frame=struct.unpack('=ii',header)
            track=np.frombuffer(f.read(n*4),'=i4')
            data=np.frombuffer(f.read(8*(17+5*n)),'=f8')
            dt=data[0]
            raw=data[1:17].reshape(4,4)
            obs=data[17:].reshape(n,5)
            pts=np.ascontiguousarray(obs[:,:3]); uv=np.ascontiguousarray(obs[:,3:])
            nominal=Bi@np.linalg.inv(raw)@B
            e=errors(nominal,pts,uv)
            second,_=second_motion(pts,uv,e,raw,dt,True,track)
            model=None
            if second['conflict']:
                model=second['_pose']; branch=2
            else:
                alt,_,_=detect(pts,uv,raw,dt,True,frame)
                if alt['alarm']:
                    model=alt['_pose']; branch=1
            if model is None:
                reply.write(struct.pack('=i',0));reply.flush();continue
            e=errors(Bi@np.linalg.inv(model)@B,pts,uv)
            ids=np.flatnonzero(e<=1.5).astype('=i4')
            assert len(ids)>=10
            reply.write(struct.pack('=ii',branch,len(ids))+np.ascontiguousarray(model,'=f8').tobytes()+ids.tobytes())
            reply.flush()

serve(os.dup(0), os.dup(1))
