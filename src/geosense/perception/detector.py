from __future__ import annotations
from dataclasses import dataclass
import numpy as np
@dataclass
class Detection:
    xyxy: tuple[float,float,float,float]
    confidence: float
    class_id: int
    embedding: np.ndarray|None=None

class YOLODetector:
    """Ultralytics YOLO adapter. Install requirements-vision.txt and provide trained weights."""
    def __init__(self, weights, device=None, conf=.25, imgsz=640):
        try: from ultralytics import YOLO
        except ImportError as e: raise RuntimeError('YOLO requires `pip install -r requirements-vision.txt`') from e
        self.model=YOLO(str(weights)); self.device=device; self.conf=conf; self.imgsz=imgsz
    def predict(self, image):
        result=self.model.predict(image,conf=self.conf,imgsz=self.imgsz,device=self.device,verbose=False)[0]
        out=[]
        if result.boxes is None: return out
        boxes=result.boxes.xyxy.cpu().numpy(); confs=result.boxes.conf.cpu().numpy(); cls=result.boxes.cls.cpu().numpy().astype(int)
        return [Detection(tuple(map(float,b)),float(c),int(k)) for b,c,k in zip(boxes,confs,cls)]
    def train(self, data_yaml, *, epochs=50, imgsz=640, batch=8, device=None, project='artifacts/yolo', name='geosense'):
        return self.model.train(data=data_yaml,epochs=epochs,imgsz=imgsz,batch=batch,device=device or self.device,project=project,name=name)
