# GeoSense Fusion — 3D Digital Twin frontend

A React + Three.js procedural road simulation. It does not load DeepSense6G recordings or require a backend to run the scene.

## Run locally

Use Node.js 22.12+ and run:

```bash
npm install
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173`.

Production build:

```bash
npm run build
npm run preview
```

## What is implemented

- Story-led landing page with Lenis smooth scrolling, scroll reveals, cursor effects and responsive layout.
- Dashboard navigation that changes the camera or intelligence control state and scrolls to the relevant workspace panel.
- Procedural road, lanes, sidewalks, buildings, trees, roadside camera, ground-mounted TX/RX masts and a ground-mounted relay mast.
- Autonomous synthetic cars, SUV, bus, truck and two pedestrians walking along offset zebra-crossing paths.
- Fixed-step actor updates, pedestrian yielding at the crossing and same-lane vehicle gap checks to avoid actor overlap.
- Overview, camera and signal camera perspectives; simulated object boxes and track labels.
- A geometric current-LOS intersection check that is separate from future trajectory forecasting.
- Future kinematic estimates at 0.5s, 1s and 2s. The route policy switches to the alternate relay path when a predicted intersection is imminent, before the simulated actor reaches the LOS volume. It keeps the alternate route while the direct path is obstructed.
- Dashboard metrics, forecast chart, scenario presets, traffic density and speed controls, detection toggles, route policy and scene events.

## Important model boundary

This website currently has **no trained model inference running**. The procedural world already knows each actor's position and motion, so its detection overlays use simulated scene state. Its early-warning predictor is a deterministic kinematic forecast from actor positions and velocities, not YOLO, ByteTrack, a trained GeoSense trajectory network, or a learned blockage-probability model.

This is intentional and labelled in the UI. It allows the synthetic 3D environment and proactive switching sequence to be demonstrated honestly. The Python models in the separate parent `GeoSense-Fusion` repository cannot be executed directly by the browser. Real model inference requires an integration service or exported browser-compatible model, matched preprocessing and temporal feature schema, and a model checkpoint compatible with those inputs. A clean integration boundary should be:

1. Three.js camera frames / actor observations.
2. Detector inference (YOLO export or Python inference service).
3. Multi-object tracker (ByteTrack/DeepSORT) and time-stamped trajectories.
4. A compatible trained trajectory/blockage model.
5. Route policy using the model's future blockage probability and an explicit switch lead-time requirement.
6. Feedback to the 3D scene showing predicted risk, actual LOS intersection and route state separately.

Do not describe this synthetic kinematic predictor as trained AI inference or interpret the displayed link quality as a measured radio channel.

## Key source locations

```text
src/
  components/       Lenis, cursor, scroll-reveal and 3D canvas wrapper
  hooks/
    useSimulation.js  Actor motion, collision/yield checks, LOS state and kinematic forecast
  pages/
    Landing.jsx       Story-led marketing site
    Dashboard.jsx     Interactive operator dashboard and navigation
  simulation/
    World.jsx         Three.js scene, actors, masts, LOS and relay beam rendering
  App.jsx
  styles.css
```

## Notes

- All positions are synthetic local-world coordinates. The wireless obstruction test is a simple bounding-volume intersection with a defined LOS corridor; it is not a calibrated 3D mmWave propagation or Fresnel model.
- The relay and endpoint `position` values are ground anchors. Antenna height is controlled by `mastHeight`.
- Actor movement and yielding are deterministic for repeatable demonstrations. The same-lane following guard is included for denser future traffic presets.
