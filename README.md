# Project POOF

Real-time, gesture-controlled webcam visual effects powered by Python, MediaPipe, OpenCV, NumPy and OBS Virtual Camera. Wave to disappear into smoke, snap to arm hand fire, or double-snap to disintegrate and reconstruct from ashes.

![Inferno synthetic demo](demos/v8_inferno.gif)

*The demos are generated from synthetic inputs; they are not recordings of a live person.*

## Version history

| Version | Development milestone |
| --- | --- |
| [V1](versions/teleport_v1.py) | Initial webcam teleportation prototype |
| [V2](versions/teleport_v2.py) | Gesture-controlled visibility toggle |
| [V3](versions/teleport_v3.py) | Procedural purple smoke |
| [V4](versions/teleport_v4.py) | Faster, silhouette-seeded smoke and shifted landing |
| [V5](versions/teleport_v5.py) | White-gray clouds; full live frame when visible |
| [V6](versions/teleport_v6.py) | Snap-controlled hand flame, embers and heat haze |
| [V7](versions/teleport_v7.py) | Directional fire, perspective fireball and face-aware snap detection |
| [V8](versions/teleport_v8.py) | Inferno disintegration, ash particles and reverse reconstruction |

## Installation (Windows, Python 3.11)

Install [Python 3.11](https://www.python.org/downloads/) and [OBS Studio](https://obsproject.com/download). Open OBS once, start and stop its Virtual Camera, then close OBS.

From the repository directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe versions\teleport_v8.py --preview-only --fast-fire --no-mirror
```

Remove `--preview-only` to output to OBS Virtual Camera. Select it in your calling application. Leave the Python process running and OBS Studio closed.

## V8 controls

| Control | Action |
| --- | --- |
| B | Capture empty room (leave the frame during countdown) |
| Wave / T | Smoke teleportation |
| Single snap / F | Arm directional fire |
| Open palm or point | Fire effect |
| Fist / X | Extinguish / disarm |
| Double snap / I | Inferno disintegration or reconstruction |
| Q / Esc | Quit |

Double snaps are distinguished from single snaps with a one-second window. Visual snap and face detection depend on visibility and frame rate. Use keyboard controls for manual testing.

The `--fast-fire` option reduces effects resolution; `--no-mirror` disables mirroring. Exposure locking is optional and camera-driver dependent (`--lock-exposure`).

## Notes

Processing takes place locally. Background captures remain in memory, not saved to disk. The repository contains historical scripts as separate snapshots; the previous iterations have not been rewritten. V2 was confirmed working with Google Meet and WhatsApp; later versions have been tested with synthetic rendering and simulated application loops. Actual performance and virtual-camera support vary with the device and calling app.

This is an entertainment VFX prototype, not a physical fire system. Built iteratively with AI-assisted development.
