from __future__ import annotations
import numpy as np

def dense_optical_flow(previous,current,*,pyr_scale=.5,levels=3,winsize=15,iterations=3):
    import cv2
    a=np.asarray(previous); b=np.asarray(current)
    if a.shape!=b.shape: raise ValueError('frames must have identical shape')
    if a.ndim==3: a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY); b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(a,b,None,pyr_scale,levels,winsize,iterations,5,1.2,0)

def box_flow_summary(flow, boxes):
    f=np.asarray(flow); out=[]
    for x1,y1,x2,y2 in boxes:
        crop=f[max(0,int(y1)):int(y2),max(0,int(x1)):int(x2)]
        if crop.size: out.append({'mean_u':float(crop[...,0].mean()),'mean_v':float(crop[...,1].mean()),'mean_speed':float(np.linalg.norm(crop,axis=-1).mean())})
        else: out.append({'mean_u':0.,'mean_v':0.,'mean_speed':0.})
    return out
