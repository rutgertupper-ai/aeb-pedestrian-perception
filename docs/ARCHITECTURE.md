# Architecture

The pipeline runs on the front camera ECU at 20 Hz (50 ms cycle).

```
camera frame
  -> preprocessing.py   exposure normalisation, lens undistortion
  -> pd-net (DNN)       pedestrian boxes + logits      (models/model_manifest.json)
  -> postprocess.py     score gate 0.35, NMS 0.5, range from box height
  -> tracker.py         alpha-beta tracks: range, lateral offset, rates, age
  -> ttc.py             time-to-collision, predicted lateral offset at impact
  -> plausibility.py    radar confirmation before full braking
  -> arbiter.py         FCW at TTC 2.6 s, partial brake 4 m/s² at 1.6 s,
                        full brake 9.8 m/s² at 0.9 s
```

Supervision in parallel:

- `odd_monitor.py`: lens blockage, low light, blur, rain, fog -> NOMINAL / DEGRADED / UNAVAILABLE
- `ood_monitor.py`: energy score on logits; OOD detections cannot trigger full braking
- `watchdog.py`: per-stage and 100 ms end-to-end latency budget
- `integrity.py`: model manifest signature and weight hash checked at start-up

Offline tooling for the ML lifecycle:

- `data_coverage.py`: minimum share per ODD attribute in the training split
- `label_qa.py`: inter-annotator agreement on a double-labelled audit sample
- `kpi.py`: release gate on scenario recall, false activation rate and latency

Target operating domain: 10-80 km/h, urban, suburban and rural roads, day and
night, dry and wet. Driver override (kick-down or steering) suppresses all
brake requests.
