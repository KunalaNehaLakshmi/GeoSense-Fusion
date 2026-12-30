import numpy as np, pandas as pd
from geosense.geometry.frames import FrameGraph
from geosense.geometry.uncertainty import monte_carlo_corridor_probability
from geosense.sensors.radar import range_doppler_map, remove_static_clutter
from geosense.sensors.lidar import filter_points
from geosense.data.synchronization import nearest_timestamp_join
from geosense.experiments.ablation import ablation_configs
from geosense.evaluation.calibration import calibration_summary

def test_frame_graph_transform():
    g=FrameGraph(); T=np.eye(4); T[0,3]=2; g.add_transform('world','camera',T)
    assert np.allclose(g.transform([0,0,0],'camera','world'),[2,0,0])

def test_uncertainty_probability():
    p=monte_carlo_corridor_probability([.5,.1],np.eye(2)*.001,[0,0],[1,0],.2,samples=1000)
    assert p>.9

def test_radar_and_lidar():
    rd=range_doppler_map(np.ones((8,16),dtype=np.complex64)); assert rd.shape==(8,16)
    assert remove_static_clutter(rd).shape==rd.shape
    pts=filter_points(np.array([[0,0,0,1],[200,0,0,1],[np.nan,0,0,1]])); assert len(pts)==1

def test_sync_and_experiments():
    ref=pd.DataFrame({'timestamp':['2024-01-01T00:00:00Z','2024-01-01T00:00:01Z']})
    cam=pd.DataFrame({'timestamp':['2024-01-01T00:00:00Z'],'x':[1]})
    out=nearest_timestamp_join(ref,{'cam':cam},tolerance='100ms'); assert out['cam__available'].tolist()==[True,False]
    assert len(ablation_configs({'a':1},{'b':[2,3]}))==3

def test_calibration_summary():
    out=calibration_summary([0,1,1,0],[.1,.9,.8,.2]); assert out['ece']<.2

def test_feature_store_roundtrip(tmp_path):
    from geosense.features.store import FeatureStore
    f=FeatureStore(tmp_path); df=pd.DataFrame({'a':[1,2]})
    f.save('demo',df,inputs={'source':'x'},config={'v':1})
    got=f.load('demo',inputs={'source':'x'},config={'v':1})
    assert got.equals(df)
    assert f.load('demo',inputs={'source':'changed'},config={'v':1}) is None

def test_pipeline_invalidation(tmp_path):
    from geosense.pipeline import GeoSensePipeline
    funcs={'dataset_audit':lambda c:{'ok':1},'synchronization':lambda c:{'ok':1}}
    p=GeoSensePipeline(tmp_path,funcs)
    p.run_stage('dataset_audit',{'v':1}); p.run_stage('synchronization',{})
    p.run_stage('dataset_audit',{'v':2})
    assert p.status()['synchronization']['status']=='stale'
