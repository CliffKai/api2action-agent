"""Run an API2Action session on an exported LIBERO tabletop scene with simulated PiPER."""
import json
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ...providers import Model
from ...session import Session
from ..sim_piper import SimPiperEnv


def main():
    out = Path(sys.argv[1])
    provider = os.getenv("API2ACTION_PROVIDER", "openai")
    model_name = os.getenv("API2ACTION_MODEL", "gpt-4o")
    offset = np.array([.29, -.08, -.905])
    scene = ET.parse(out / "source.xml")
    world = scene.find("worldbody")
    world.remove(world.find("body[@name='robot0_base']"))
    for tag in ("actuator", "contact", "equality", "sensor", "tendon"):
        node = scene.find(tag)
        if node is not None:
            scene.getroot().remove(node)
    poses = json.loads((out / "initial.json").read_text())

    def xyz(v):
        return " ".join(map(str, v))

    for elem in world:
        name = elem.get("name")
        if name in poses:
            pos, quat = poses[name]
            elem.set("quat", xyz(quat))
        else:
            pos = np.fromstring(elem.get("pos", "0 0 0"), sep=" ")
        elem.set("pos", xyz(offset + pos))

    base = Path(__file__).resolve().parent.parent / "mujoco_assets" / "piper"
    robot = ET.parse(base / "scene.xml")
    for e in robot.find("asset"):
        if e.tag == "mesh":
            e.set("file", str(base / e.get("file")))
        if e.tag == "mesh" or e.get("name") in ("arm_mat", "finger_mat", "pad_mat"):
            scene.find("asset").append(e)
    arm = robot.find("worldbody/body[@name='base_link']")
    import mujoco
    for body in arm.iter("body"):
        if "euler" in body.attrib:
            quat = np.empty(4)
            mujoco.mju_euler2Quat(quat, np.fromstring(body.attrib.pop("euler"), sep=" "), "XYZ")
            body.set("quat", xyz(quat))
    world.append(arm)
    world.append(robot.find("worldbody/camera[@name='third_person']"))
    scene.getroot().append(robot.find("actuator"))
    scene.write(out / "scene.xml", encoding="unicode")

    env = SimPiperEnv()
    env.scene_path = out / "scene.xml"
    with env, (out / "trajectory.jsonl").open("x", encoding="utf8") as log:
        session = Session(env, Model(provider, model_name), out, log, 80, max_thinking_turns=2)
        session.record("session", env="libero-spatial-piper", model=model_name, seed=17)
        try:
            session.run("Pick up the black bowl from table center and place it on the plate. Retract and confirm using the two camera views.")
        finally:
            env._mj.mj_forward(env._model, env._data)
            final = {name: [*(env._data.body(name).xpos - offset), *env._data.body(name).xquat] for name in poses}
            (out / "final.json").write_text(json.dumps(final))


if __name__ == "__main__":
    main()
