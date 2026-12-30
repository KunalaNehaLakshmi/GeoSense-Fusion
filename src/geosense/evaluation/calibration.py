from __future__ import annotations
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression

def calibration_summary(y_true,probabilities,n_bins=10):
    y=np.asarray(y_true,int); p=np.clip(np.asarray(probabilities,float),0,1)
    if len(y)!=len(p) or len(y)==0: raise ValueError('y_true and probabilities must be non-empty and equal length')
    edges=np.unique(np.quantile(p,np.linspace(0,1,n_bins+1)))
    if len(edges)<2: edges=np.array([0.,1.])
    ids=np.clip(np.digitize(p,edges[1:-1],right=True),0,len(edges)-2)
    mean=[]; frac=[]; weights=[]
    for b in range(len(edges)-1):
        mask=ids==b
        if mask.any(): mean.append(float(p[mask].mean())); frac.append(float(y[mask].mean())); weights.append(int(mask.sum()))
    ece=float(np.average(np.abs(np.asarray(mean)-np.asarray(frac)),weights=weights))
    return {'mean_predicted':mean,'fraction_positive':frac,'bin_counts':weights,'ece':ece}

def fit_isotonic(y_true,probabilities):
    return IsotonicRegression(out_of_bounds='clip').fit(np.asarray(probabilities),np.asarray(y_true))
