"""Export a seeded LIBERO episode or evaluate its terminal object configuration."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv

root = Path(sys.argv[1])
out = Path(sys.argv[2])
task = "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
np.random.seed(17)
env = ControlEnv(str(root / "bddl_files/libero_spatial" / (task + ".bddl")),
                 use_camera_obs=False, has_offscreen_renderer=False, hard_reset=False)
env.reset()
sim = env.env.sim
model = env.env.model
if len(sys.argv) == 3:
    xml = ET.fromstring(model.get_xml())
    (out / "source.xml").write_text(ET.tostring(xml, encoding="unicode"))
    names = list(env.env.objects_dict) + list(env.env.fixtures_dict)
    poses = {}
    for name in names:
        obj = env.env.objects_dict.get(name) or env.env.fixtures_dict[name]
        if not hasattr(obj, "root_body"):
            continue
        body = obj.root_body
        i = sim.model.body_name2id(body)
        poses[body] = [sim.data.body_xpos[i].tolist(), sim.data.body_xquat[i].tolist()]
    (out / "initial.json").write_text(json.dumps(poses))
    print(poses, env.check_success())
else:
    for name, pose in json.loads(Path(sys.argv[3]).read_text()).items():
        bid = sim.model.body_name2id(name)
        jid = sim.model.body_jntadr[bid]
        if sim.model.body_jntnum[bid] and sim.model.jnt_type[jid] == 0:
            adr = sim.model.jnt_qposadr[jid]
            sim.data.qpos[adr:adr+7] = pose
    sim.forward()
    result = {"predicate": "On akita_black_bowl_1 plate_1", "success": bool(env.check_success())}
    print(result)
    (out / "verdict.json").write_text(json.dumps(result))
env.close()
