# Source and data provenance

This review copy was assembled on 20 December 2026 from the recorded 13 December milestone trials. The 18 configurations identify the files logged by the controller and their SHA-256 digests. [sources.json](evidence/sources.json) maps each trial to the matching files in this copy. It lists the files hashed at run time, which are a subset of the dependencies.

| Component | Version or identifier | Use |
|---|---|---|
| [RoboCasa](https://github.com/robocasa/robocasa/blob/3f5723029b0ecc8dc9793562c6fa129aa74d6e76/robocasa/models/assets/scenes/kitchen_layouts/U_shaped_large.yaml) | 3f572302 | U-shaped large kitchen, layout 6, styles 4 and 9 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 3.2.6 | Contact dynamics and simulated sensors |
| [VLAI Robotics L1](https://github.com/VLAIRobotics/l1_air_release/tree/658f183eb41a2492984c59e35fa67ccc63bd91f7/publish/modules/src/l1_description) | 658f183e | URDF, joint limits and link geometry |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | [Checkpoint digests](src/vlai_l1/models.sha256) | Text-conditioned cup detection in the head view |
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | ViT-T | Cup masks in the head and wrist images |

The two virtual cameras model a head-mounted Femto Bolt and a right-wrist RealSense D405 with assumed poses and ideal depth. Both fixture tasks use image color, depth and known dimensions. A finite Chinese and English grammar routes commands. The robot executes inverse kinematics and torque control. The first eight fixture records use [command_v1.py](src/vlai_l1/vc_archive/command_v1.py), including the two original faucet speed exceptions. The last two single-action retests use [command.py](src/vlai_l1/command.py). To inspect the earlier revision as a drop-in module, use it in place of command.py in a separate simulation workspace with its sibling imports.

The source folder includes the project controllers, their earlier geometry baselines, inspection tools, parser tests, rendering utilities and four scene preparation scripts. It omits vendor SDKs, meshes, model binaries, generated scene files, private server configuration and user documents. Obtain external components from the upstream providers under their terms. This package does not grant redistribution rights to those materials.

The trace JSON files retain their recorded bytes. In cup configuration and result JSON, absolute server directories have been replaced with project-relative scene labels. The fixture ledger retains only the ten trial records and two translation diagnostics. Separate web-session entries have been excluded. The two verification scripts, combined CSV and offline viewer were prepared for review after the experiments. Checksums allow comparisons against this snapshot. They do not certify authorship.
