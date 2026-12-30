"""Information ceiling: replace every estimated track by the EXACT ground-truth state (tiny covariance, true class, true UE position)
and push it through the same Monte-Carlo LOS features. Reports (a) the unlearned score and (b) a learned GRU on those features.
If the ceiling is not much above the sensor-based models, no fusion architecture can help."""
import json, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
from geosense.experiments.dataset import SPECS, ensure_sequence
from geosense.experiments.benchmark import MODS, T, AVAIL
from geosense.geometry.los import LOSLink
from geosense.geometry.world_tracker import CLASS_GEOMETRY
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.trainer import TrainConfig, build_arrays, fit, horizon_metrics, predict_proba
from geosense.processing.sequence import GEOM_FEATS, _geom_features
from geosense.sim import scene as S

class _Obj:
    def __init__(self, x, kind, tid): self.x, self.P, self.cls, self.track_id = x, np.diag([0.02 ** 2, 0.02 ** 2, 0.05 ** 2, 0.05 ** 2]), kind, tid
    @property
    def geometry(self): return CLASS_GEOMETRY[self.cls]

def add_gt_features(df, seed):
    cfg = S.SceneConfig(); sc = S.build_scene(seed, cfg); rows = []
    for k, t in enumerate(df["t"].to_numpy()):
        link = LOSLink(tuple(cfg.tx), (*sc["ue_xy"][k], cfg.ue_z))
        objs = [_Obj(np.r_[a.pos(t), a.vel()], a.kind, i) for i, a in enumerate(sc["actors"]) if a.active(t)]
        rows.append(_geom_features(objs, link, t))
    out = df.copy(); out[[f"gt_{f}" for f in GEOM_FEATS]] = np.array(rows); return out

cache = "data/processed/synthetic"; dfs = {}
for split in ("train", "val", "test_A"):
    dfs[split] = [add_gt_features(ensure_sequence(split, sd, c, w, o, cache)[0], sd) for sd, c, w, o in SPECS[split]]
res = {"unlearned_gt_state_AP": {}, "learned_gt_state_GRU_AP": {}}
d = pd.concat(dfs["test_A"])
for h, col in (("y_0.1", "gt_p01"), ("y_0.5", "gt_p05"), ("y_1", "gt_p10")):
    m = (d.blocked == 0) & d[h].notna(); res["unlearned_gt_state_AP"][h] = float(AP(d.loc[m, h], d.loc[m, col]))
md = {"geom_gt": [f"gt_{f}" for f in GEOM_FEATS], "power": MODS["power"], "gps": MODS["gps"]}
tr, va, te = (build_arrays(dfs[s], md, T, avail_cols=AVAIL) for s in ("train", "val", "test_A")); aps = {"y_0.1": [], "y_0.5": [], "y_1": []}
for seed in (0, 1, 2):
    m = FusionTemporalModel({k: len(v) for k, v in md.items()}, "concat", "gru", d=48); fit(m, tr, va, TrainConfig(epochs=20, seed=seed))
    hm = horizon_metrics(te["y"], predict_proba(m, te))
    for h in aps: aps[h].append(hm[h]["ap"])
res["learned_gt_state_GRU_AP"] = {h: {"mean": float(np.mean(v)), "std": float(np.std(v))} for h, v in aps.items()}
json.dump(res, open("results/ceiling.json", "w"), indent=1); print(json.dumps(res, indent=1))
