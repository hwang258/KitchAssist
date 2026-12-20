# Reproducing the milestone measurements

## 1. Check recorded outcomes with Python

Run `python -B verify.py` from the package root. Tested on Python 3.12. The script checks files listed in `SHA256SUMS`, compares the original trace hashes with [checked metrics](evidence/checked_metrics.json), applies the criteria below, and parses the ten saved fixture requests again. It reads peak joint speeds, counter support names and unexpected contacts from the recorded summaries. It leaves the evidence unchanged.

| Report item | Where to look |
|---|---|
| Kitchen and cup images, Figures 1 and 2 | [Scene](media/kitchen.png), [head view](media/cup_head_input.png), [wrist view](media/cup_wrist_input.png), [camera pose](evidence/runs/pilot01/9-dual-0/head/capture.json) and [head mask count](evidence/runs/pilot01/9-dual-0/head/gate.json) |
| Cup pairs, Table 1 | [Eight trials](evidence/audit_all.json). Each entry has a relative path under `evidence/`. Style 4 and style 9 use the same layout. |
| Cup displacement by phase, Figure 3 | [Head trace](evidence/runs/bias15/9-head-15/trace.json) and [dual trace](evidence/runs/bias15/9-dual-15/trace.json). Use the last sample of each phase. The video comparison uses the separate +30 mm pair. |
| Door and faucet, Figure 4 and Table 2 | [Door overlay](media/vc_fr1_wrist.png), [lever overlay](media/vc_fa1_wrist.png), [trial ledger](evidence/commands/command_audit.json). Use `vc_fr1` and `vc_fa1` for full cycles. |
| Historical physics check | [9-dual-0 replay record](evidence/runs/pilot01/9-dual-0/physics_recheck.json). The offline checks below do not re-run this experiment. |

### Reading the 18 rows

- **Cups.** Each of 20 consecutive hold samples at 20 Hz must show a lift above 40 mm and normal force above 0.02 N at each finger. Base drift must remain below 1 mm. The cup must finish supported by the counter, within 8 mm of its starting height, with fingers clear. Horizontal error is the Euclidean distance between the initial and final XY coordinates. It is a separate outcome. The injected X bias changes the estimated camera position, leaving the first image unchanged.
- **Fixtures.** The left door must open past 0.70 rad and the faucet lever past 0.40 rad. The absolute closing angle must stay below 0.10 rad. Check relevant hold and withdrawal samples, contact in each requested direction, final release and absence of unexpected robot contacts. A standalone close starts open. Blank cells denote a direction that was not requested. The door uses a simplified passive hinge. The faucet task evaluates lever motion only.
- **Speed.** The limit is 0.20 rad/s for J1–J6 of the right arm in cup runs and both arms in fixture runs. The head-only +30 mm cup run and the first single-action faucet runs exceeded it. Faucet retests extended the opening withdrawal or closing approach from 4.5 s to 5.6 s. Compare `vc_faopen1` with `vc_faopen2` and `vc_faclose1` with `vc_faclose2`.
- **Fixture translation.** The door moved +8 mm in Y and the sink moved −8 mm in X. Subtract each baseline target from its shifted counterpart, then compare the 3D difference with the applied shift. Residuals were 1.301 mm and 0.079 mm. The 1 mm tolerance is diagnostic. The door exceeded it even though the cycle completed.

The eight cup observations come from four matched pairs. The ten fixture trials include both repeats and controlled translations. Independent web retries, earlier development trials and parser tests are outside these counts. The figures do not estimate a general success probability.

## 2. Optional camera and control checks

Extract `KitchAssist-Sensors.zip` into the **same directory as verify.py**. The resulting path should be `sensors/SHA256SUMS`. Use a clean Python 3.12 environment. The following commands install only the optional analysis dependencies and then check the recordings.

```sh
python -m pip install -r requirements-sensors.txt
python -B verify_sensors.py
```

The script pairs each run's metadata in `evidence/` with the corresponding directory under `sensors/`. Both keep the same run IDs. The optional files include RGB, registered depth in metres, head NFOV depth, masks, camera joint states, initial states, 20 Hz poses and 1 kHz actuator inputs. The first 208 poses in each cup pair match. The script refits the rim in 12 saved cup masks and recomputes 20 fixture measurements from RGB-D. It also tests 40 blank or missing-depth inputs. The cup masks are saved network predictions. This check does not load weights or integrate equations of motion.

## 3. Generating new simulations on a prepared workstation

The original runs used a Linux environment with an RTX 4090, EGL, MuJoCo 3.2.6 and layout 6, seed 42. **The ZIP files support offline review. Full simulation requires separate assets and environment setup.** These launch examples document the prepared system. A fresh installation from the ZIP alone has not been validated.

1. Install MuJoCo, NumPy, SciPy, Pillow, OpenCV, ImageIO and FFmpeg. Use the recorded [RoboCasa revision](SOURCES.md) with compatible robosuite and local assets for scene generation. Place the upstream L1 package at `src/vlai_l1/l1_description/` with `l1.urdf` and its mesh directory.
2. For cups, use [u_kitchen_scene.py](src/scene_setup/u_kitchen_scene.py) to create and reset the fixed source kitchen for `PnPCounterToSink` and save each snapshot. The expected folders are `src/u_kitchen/cpu_snapshot/` (style 9) and `src/u_kitchen/style4_snapshot/` (style 4), each with `scene.xml` and `init_state.npz`. [convert.py](src/vlai_l1/convert.py) replaces the original robot with the L1. XML asset references must resolve on the workstation.
3. For fixtures, [scene setup](src/scene_setup/) contains the kitchen export and initial geometry helpers. The L1 scene builders are [fridge_full.py](src/vlai_l1/fridge_full.py) and [faucet_smooth.py](src/vlai_l1/faucet_smooth.py). The command runner expects prepared scenes at `src/vlai_l1/fridge_full02/fridge_scene.xml` and `src/vlai_l1/faucet03/scene.xml`. Use `command.py` for the RGB-D trials. The builders' own tests use preselected geometry.
4. For cup vision, the worker in [experiment.py](src/vlai_l1/experiment.py) expects `src/venv-pi05/bin/python` with PyTorch, Transformers, timm, Pillow and NumPy. The directory name is historical. The worker runs Grounding DINO Tiny and MobileSAM. Place the detector and processor under `src/weights/perception/grounding-dino-tiny/` and MobileSAM at `src/src-sim/mobile-sam/` with `weights/mobile_sam.pt`. Confirm the binary hashes against [models.sha256](src/vlai_l1/models.sha256).

Run from `src/vlai_l1/` with the simulation environment active. Use a fresh output path for each run.

```sh
export MUJOCO_GL=egl
python experiment.py results/cups 9-head-15 9-dual-15
python command.py --text "Open and close the fridge door" --out results/door
python command.py --text "Turn the faucet on and then off" --out results/tap
```

These examples use the latest archived controller. The original `audit.py`, `report.py`, `audit_commands.py` and rendering scripts assume the complete working tree and can write outputs. Use the two root-level verification scripts for this curated snapshot. The controllers target a simulated L1 only. Physical calibration, hardware control and mobile navigation were outside the milestone.
