"""Fixed-base Panda in the published RoboCasa U-shaped large kitchen (old 24-task release)."""
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

LAYOUT = 6
STYLES = {9: "Mediterranean", 4: "Modern 2"}
BLUEPRINT = "https://github.com/robocasa/robocasa/blob/3f5723029b0ecc8dc9793562c6fa129aa74d6e76/robocasa/models/assets/scenes/kitchen_layouts/U_shaped_large.yaml"
JOINTS = tuple("mobilebase0_joint_" + name for name in
               ("mobile_forward", "mobile_side", "mobile_yaw", "torso_height"))
BODY = "mobilebase0_base"
CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]


def _lock_xml(xml, pose):
    tree = ET.fromstring(xml)
    root_body = tree.find(".//worldbody/body[@name='robot0_base']")
    if root_body is None or root_body.find("body[@name='mobilebase0_base']") is None:
        raise ValueError("Expected the PandaMobile base hierarchy")
    if pose is not None:
        x, y, yaw = pose
        z = root_body.get("pos", "0 0 0").split()[2]
        root_body.set("pos", f"{x} {y} {z}")
        root_body.set("quat", f"{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}")
    equality = tree.find("equality")
    if equality is None:
        equality = ET.SubElement(tree, "equality")
    for name in JOINTS:
        if tree.find(f".//worldbody//joint[@name='{name}']") is None:
            raise ValueError(f"Missing base joint in scene XML: {name}")
        constraint = "fyp_lock_" + name
        if equality.find(f"joint[@name='{constraint}']") is None:
            ET.SubElement(equality, "joint", name=constraint, joint1=name,
                          polycoef="0 0 0 0 0", solref="0.004 1", solimp="0.99 0.9999 0.001")
    return ET.tostring(tree, encoding="unicode")


class FixedKitchen:
    """Keep the model's original state/action interface; verify the physical base after every step."""
    def __init__(self, env, pose=None, expected_cup=False):
        if not env.hard_reset:
            raise ValueError("The fixed base requires an XML-rebuilding reset")
        self.env = env
        self.pose = pose
        self.expected_cup = expected_cup
        env.set_xml_processor(lambda xml: _lock_xml(xml, pose))
        self.initial = None
        self.record = {}

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _measure(self):
        sim = self.env.sim
        p = np.array(sim.data.body_xpos[self.body_id], copy=True)
        R = sim.data.body_xmat[self.body_id].reshape(3, 3)
        return p, math.atan2(R[1, 0], R[0, 0]), sim.data.qpos[self.addr].copy()

    def reset(self):
        obs = self.env.reset()
        model = self.env.sim.model
        eq_names = [model._model.equality(i).name for i in range(model.neq)]
        for joint in JOINTS:
            i = eq_names.index("fyp_lock_" + joint)
            if not self.env.sim.data._data.eq_active[i]:
                raise RuntimeError(f"Inactive equality on {joint}")
        self.addr = [model.jnt_qposadr[model.joint_name2id(j)] for j in JOINTS]
        self.body_id = model.body_name2id(BODY)
        self.initial = self._measure()
        p, yaw, q = self.initial
        if self.expected_cup and self.env.get_obj_lang("obj") != "cup":
            raise ValueError("Wrong target object for the cup task")
        if self.env.layout_id != LAYOUT or self.env.style_id not in STYLES:
            raise ValueError("Unexpected kitchen layout or style after reset")
        self.record = dict(layout_id=self.env.layout_id, style_id=self.env.style_id,
                           layout="U_SHAPED_LARGE", style=STYLES[self.env.style_id], blueprint=BLUEPRINT,
                           base_body=BODY, physical_locks=list(JOINTS), requested_xy_yaw=self.pose,
                           initial_world_position=p.tolist(), initial_world_yaw_rad=yaw,
                           initial_joint_positions=q.tolist(), checked_control_steps=0,
                           max_base_translation_m=0.0, max_base_yaw_rad=0.0,
                           max_base_or_torso_joint_displacement=0.0,
                           threshold_m_and_rad=0.001, stationary=True)
        if self.pose is not None:
            x, y, requested_yaw = self.pose
            angle_error = math.remainder(yaw - requested_yaw, 2 * math.pi)
            if max(np.linalg.norm(p[:2] - [x, y]), abs(angle_error)) > 0.001:
                raise RuntimeError("MuJoCo base pose does not match explicitly requested world pose")
        return obs

    def step(self, action):
        if self.initial is None:
            raise RuntimeError("Call reset() before stepping this fixed-base kitchen")
        observation = self.env.step(action)
        p, yaw, q = self._measure()
        p0, yaw0, q0 = self.initial
        readings = dict(max_base_translation_m=float(np.linalg.norm(p - p0)),
                        max_base_yaw_rad=abs(math.remainder(yaw - yaw0, 2 * math.pi)),
                        max_base_or_torso_joint_displacement=float(np.max(np.abs(q - q0))))
        for key, value in readings.items():
            self.record[key] = max(value, self.record[key])
        self.record["checked_control_steps"] += 1
        self.record["stationary"] = all(math.isfinite(x) and x <= 0.001 for x in readings.values())
        if not self.record["stationary"]:
            raise RuntimeError(f"Measured fixed-base motion exceeds tolerance: {readings}")
        return observation


def fix_base(env, pose=None):
    return FixedKitchen(env, pose=pose)


def create_env(task_name, seed=42, *, style=None, base_pose=None, **kwargs):
    import robocasa
    import robosuite
    style = int(os.environ.get("FYP_U_STYLE", 9) if style is None else style)
    if style not in STYLES:
        raise ValueError(f"Supported styles: {list(STYLES)}")
    if base_pose is None and os.environ.get("FYP_U_BASE_POSE"):
        base_pose = [float(x) for x in os.environ["FYP_U_BASE_POSE"].split(",")]
    if base_pose is not None and (len(base_pose) != 3 or not np.isfinite(base_pose).all()):
        raise ValueError("Expected finite base world x,y,yaw_radians")
    if any(key in kwargs for key in ("layout_ids", "style_ids", "layout_and_style_ids", "hard_reset", "robots")):
        raise ValueError("Scene layout and model must be set by the fixed-base adapter")
    expect_cup = task_name == "PnPCounterToSink"
    if expect_cup:
        if kwargs.get("obj_groups", "cup") != "cup":
            raise ValueError("This placement task requires a cup")
        kwargs["obj_groups"] = "cup"
    # Kitchen v0.1 has no segmentations constructor argument. RobotEnv rebuilds
    # its camera observables on hard reset from a list of segmentations per camera.
    segmentation = kwargs.pop("camera_segmentations", None)
    if segmentation not in (None, "instance"):
        raise ValueError("Supported optional segmentation mode: instance")
    config = dict(robots="PandaMobile", controller_configs=robosuite.load_composite_controller_config(robot="PandaOmron"),
                  camera_names=CAMERAS, camera_widths=128, camera_heights=128,
                  has_renderer=False, has_offscreen_renderer=True, ignore_done=True,
                  use_object_obs=True, use_camera_obs=True, camera_depths=False,
                  obj_instance_split="B", translucent_robot=False, generative_textures=None,
                  randomize_cameras=False, hard_reset=True, layout_and_style_ids=[(LAYOUT, style)])
    config.update(kwargs)
    env = robocasa.make(env_name=task_name, seed=seed, **config)
    if segmentation is not None:
        env.camera_segmentations = [[segmentation] for _ in env.camera_names]
    return FixedKitchen(env, pose=base_pose, expected_cup=expect_cup)


def save_snapshot(env, destination):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "scene.xml").write_text(env.sim.model.get_xml())
    np.savez(dest / "init_state.npz", qpos=env.sim.data.qpos.copy(), qvel=env.sim.data.qvel.copy(),
             time=env.sim.data.time)
    (dest / "fixed_base.json").write_text(json.dumps(env.record, indent=2))
