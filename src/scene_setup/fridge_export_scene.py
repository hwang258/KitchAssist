"""Export the open-source legacy RoboCasa U kitchen before fixture adaptation."""
import argparse
from pathlib import Path

import robocasa
import robosuite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    env = robocasa.make(
        env_name="OpenDrawer",
        robots="PandaMobile",
        controller_configs=robosuite.load_composite_controller_config(robot="PandaOmron"),
        layout_and_style_ids=[(6, 9)],
        seed=42,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        translucent_robot=False,
        obj_instance_split="B",
    )
    try:
        env.reset()
        assert (env.layout_id, env.style_id) == (6, 9)
        args.output.write_text(env.sim.model.get_xml())
    finally:
        env.close()


if __name__ == "__main__":
    main()
