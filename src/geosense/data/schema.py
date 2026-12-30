from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class ScenarioSchema:
    timestamp: str
    blockage_label: str
    sequence_id: str|None=None
    image_path: str|None=None
    gps_columns: tuple[str,...]=()
    receive_power_columns: tuple[str,...]=()
    radar_path: str|None=None
    lidar_path: str|None=None
    def validate(self,columns):
        required=[self.timestamp,self.blockage_label]+([self.sequence_id] if self.sequence_id else [])
        missing=[c for c in required if c not in columns]
        if missing: raise ValueError(f'Scenario schema columns missing: {missing}')
        return True
