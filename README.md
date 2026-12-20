# KitchAssist • Group 3

**Language-Guided Embodied AI for Kitchen Mobile Manipulation**  
Milestone experiments · Hanting Wang · 13 December 2026

This snapshot covers the simulated VLAI L1 at three fixed workstations in one U-shaped RoboCasa kitchen. A typed request selects a predefined skill. The robot uses its head camera to find the target and can refine the estimate once with its wrist camera before contact.

**Start here.** Extract the main ZIP and open [index.html](index.html) locally. It plays the three clips, compares the cup trials and links each run to its settings, trace and outcome. The page works offline. In a repository preview, use the links below or download the folder first.

| Recorded demonstration | Evidence to inspect | Source |
|---|---|---|
| [Lift a cup and put it back](media/L1_Cup.mp4) · 12 s | [Finger contact and height](evidence/runs/pilot01/9-dual-0/result.json) | [Cup vision](src/vlai_l1/vision.py) and [controller](src/vlai_l1/experiment.py) |
| [Operate the door and lever](media/L1_Fixtures.mp4) · 36 s | [Left refrigerator door](evidence/commands/vc_fr1/result.json) and [faucet](evidence/commands/vc_fa1/result.json) | [Handle localization](src/vlai_l1/handle_rgbd.py) and [recorded controller](src/vlai_l1/vc_archive/command_v1.py) |
| [Compare two grasps at +30 mm](media/Demo_Cup_Comparison.mp4) · 23 s | [Head only](evidence/runs/bias_head/9-head-30/result.json) and [head plus wrist](evidence/runs/bias_dual/9-dual-30/result.json) | [Grasp evaluation](src/vlai_l1/audit.py) |

The clips use accelerated or synchronized playback. Each station starts independently. The command grammar is in [intent.py](src/vlai_l1/intent.py). The demonstrations use geometric control, with Grounding DINO Tiny and MobileSAM for the cup. The base and lift stay fixed. Travel, learned action policies and physical hardware remain outside this evaluation.

## What the tests show

All eight cup runs met the hold and release criteria. With a +15 mm offset in the estimated head camera position, the final horizontal displacement was 33.40 mm with the head alone and 11.10 mm after a wrist update. At zero offset the differences were under 0.25 mm. Each condition has one matched pair. The results describe those starts only.

All ten door and faucet runs completed the requested motion. Three runs across the full set exceeded the joint speed check. The [18-row results table](results.csv) keeps those runs and the two slower faucet retests. The shifted door also exceeded a separate 1 mm localization tolerance.

## Check the evidence

Use Python 3.10 or later in this folder. These commands use only the standard library.

```sh
python -B verify.py
python -B src/vlai_l1/test_intent.py -v
```

Expect 8/8 cup and 10/10 fixture tasks, with speed checks of 7/8 and 8/10 respectively. The checker should **report** three speed exceptions and one translation exception. Exit code zero means the measurements agree with the recorded outcomes. The six parser test groups exercise accepted and rejected requests separately from physical trials.

For data files, scripts and the setup required for new simulation runs, see [Reproduction notes](REPRODUCE.md). The optional sensor ZIP supports additional geometry checks. No server account is needed for either offline check.

## Scope and contributors

This is the simulation and evaluation portion of Group 3's milestone. Hanting Wang selected the simulation platform, tasks and camera arrangement. OpenAI Codex assisted with implementation, execution, data analysis, report drafting and preparation of these review files. The package includes project code and simulation outputs. The robot description, external libraries, kitchen assets and model checkpoints have separate upstream terms. See [Sources and versions](SOURCES.md). For course review within the project team and teaching staff.
