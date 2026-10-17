"""Fresh process for final refit, so calibration graphs do not overlap RAM."""
import json
from pathlib import Path
from scene_recon.region import sfm
from scene_recon.region.schema import atomic_json
R=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/calibrated-run')
checkpoint=json.loads((R/'accepted-calibration-checkpoint.json').read_text())
mission=json.loads((R/'mission-config.json').read_text())
rows=json.loads((R/'rows.json').read_text())
print('Starting fixed-camera all-observation refit in a fresh process',flush=True)
final=sfm.final_refit(R,checkpoint,rows,mission)
atomic_json(R/'final-checkpoint.json',final)
print('Calibrated all-observation refit complete',flush=True)
