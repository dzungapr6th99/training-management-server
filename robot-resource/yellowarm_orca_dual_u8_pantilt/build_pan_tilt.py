"""Build the optional Astra pan/tilt variant from the current U8 robot."""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEM = "YellowArm_Two_ORCA_U8_PanTilt"
PAN = "head_camera_pan_joint"
TILT = "head_camera_tilt_joint"
LENS = "head_camera_link"
VELOCITY = 0.6  # rad/s, prototype limit
PAN_LIMIT = (-100, 100)
TILT_LIMIT = (-15, 65)  # positive is down
LOOK_TARGETS = {
    "customer": (0.0, 1.38, 1.72),
    "shelf_left": (-0.85, 0.29, 1.05),
    "shelf_center": (0.0, 0.66, 1.05),
    "shelf_right": (0.85, 0.29, 1.05),
}
# Origins expressed in each parent frame. The stand faces world +Y.
PAN_ORIGIN = (0.0, 0.0275, 1.524)
TILT_ORIGIN = (0.0, 0.0, 0.075)
LENS_ORIGIN = (0.045, 0.0, 0.010)


def xyz(values):
    return " ".join(f"{v:.10g}" for v in values)


def body(robot, name, mass, center, inertia):
    link = ET.SubElement(robot, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=xyz(center), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(inertial, "inertia", ixx=str(inertia[0]), ixy="0", ixz="0",
                  iyy=str(inertia[1]), iyz="0", izz=str(inertia[2]))
    return link


def box(link, name, size, center, rgba=None):
    for tag in (("visual", "collision") if rgba is not None else ("collision",)):
        part = ET.SubElement(link, tag, name=name)
        ET.SubElement(part, "origin", xyz=xyz(center))
        ET.SubElement(ET.SubElement(part, "geometry"), "box", size=xyz(size))
        if tag == "visual":
            mat = ET.SubElement(part, "material", name=name)
            ET.SubElement(mat, "color", rgba=rgba)


def joint(robot, name, parent, child, center, rotation=(0, 0, 0), axis=None, limits=None):
    node = ET.SubElement(robot, "joint", name=name, type="fixed" if axis is None else "revolute")
    ET.SubElement(node, "parent", link=parent)
    ET.SubElement(node, "child", link=child)
    ET.SubElement(node, "origin", xyz=xyz(center), rpy=xyz(rotation))
    if axis is not None:
        ET.SubElement(node, "axis", xyz=xyz(axis))
        low, high = map(math.radians, limits)
        ET.SubElement(node, "limit", lower=str(low), upper=str(high), effort="0.6", velocity=str(VELOCITY))


def look_angles(target):
    x, y, z = (value - origin for value, origin in zip(target, PAN_ORIGIN))
    distance = math.hypot(x, y)
    dz = z - TILT_ORIGIN[2]
    # The optical centre is 10 mm above the tilt axis. Solve for a ray through
    # the target with that offset before applying the lens's forward offset.
    pan = math.atan2(-x, y)
    tilt = math.atan2(-dz, distance) + math.asin(LENS_ORIGIN[2] / math.hypot(distance, dz))
    return pan, tilt


def build():
    source = HERE / "YellowArm_Two_ORCA_U8.urdf"
    robot = ET.parse(source).getroot()
    robot.set("name", STEM)
    base = robot.find("./link[@name='dual_base']")
    visual = base.find("./visual[@name='astra_camera']")
    base.remove(visual)
    robot.remove(robot.find("./joint[@name='head_camera_mount']"))

    box(base, "pan_servo_base", (0.070, 0.066, 0.048), (0, 0.0105, 1.500), "0.17 0.19 0.23 1")
    pan = body(robot, "head_camera_pan_link", 0.22, (0, -0.02, 0.026), (0.00145, 0.0002, 0.00135))
    box(pan, "yaw_turntable", (0.048, 0.238, 0.008), (0, 0, 0.004), "0.22 0.30 0.39 1")
    box(pan, "tilt_idler_support", (0.028, 0.0085, 0.080), (0, 0.10875, 0.048), "0.22 0.30 0.39 1")
    box(pan, "tilt_servo_support", (0.038, 0.0075, 0.038), (0, -0.10825, 0.027), "0.22 0.30 0.39 1")
    box(pan, "tilt_servo_case", (0.025, 0.035, 0.045), (0, -0.124, 0.0625), "0.17 0.19 0.23 1")
    joint(robot, PAN, "dual_base", pan.get("name"), PAN_ORIGIN, (0, 0, math.pi / 2), (0, 0, 1), PAN_LIMIT)

    tilt = body(robot, "head_camera_tilt_link", 0.32, (0.01, 0.005, 0.008), (0.00075, 0.00025, 0.00078))
    box(tilt, "camera_cradle", (0.054, 0.207, 0.007), (0.004, 0, -0.0285), "0.27 0.36 0.43 1")
    for side, y in (("left", 0.100), ("right", -0.100)):
        box(tilt, f"cradle_{side}_ear", (0.028, 0.007, 0.040), (0, y, -0.007), "0.27 0.36 0.43 1")
    box(tilt, "astra_body_envelope", (0.079, 0.166, 0.030), (0.0055, -0.010, 0.010))
    box(tilt, "astra_foot_envelope", (0.066, 0.140, 0.021), (0.012, -0.010, -0.0145))
    visual.find("origin").attrib.update(
        xyz=xyz((LENS_ORIGIN[0] + 0.00747, LENS_ORIGIN[1] + 0.0113, LENS_ORIGIN[2] + 0.0422)),
        rpy=xyz((math.pi / 2, 0.0, math.pi / 2)),
    )
    tilt.append(visual)
    joint(robot, TILT, pan.get("name"), tilt.get("name"), TILT_ORIGIN, axis=(0, 1, 0), limits=TILT_LIMIT)
    joint(robot, "head_camera_mount", tilt.get("name"), LENS, LENS_ORIGIN)

    path = HERE / f"{STEM}.urdf"
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    spec = json.loads((HERE / "embodiment.yaml").read_text(encoding="utf-8"))
    spec.update(id="yellowarm_two_orca_u8_as5047p_pan_tilt", version=1, urdf=path.name,
                usd=f"usd/{STEM}_sim.usda")
    spec["joint_groups"]["head_camera"] = [PAN, TILT]
    spec["action_spaces"]["head_camera"] = {"groups": ["head_camera"]}
    spec["angle_convention"] += "; camera pan positive left, tilt positive down, both in rad"
    spec["head_camera_presets_rad"] = {name: look_angles(point) for name, point in LOOK_TARGETS.items()}
    (HERE / "embodiment_pan_tilt.yaml").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(path)
    return path


if __name__ == "__main__":
    build()
