"""Joint effort/velocity limits of the YellowArm U8 arms from the CAD transmission and the motor/driver data.
Run: python compute_joint_limits.py  -> joint_limits_u8.json (read by build_urdf.py)

Transmission (counted/measured in the CAD, see YellowArm_Two_ORCA_U8_Belts/Planetary README):
  J1        : HTD-3M belt 42 -> 113 teeth, then planetary sun 20 / ring 60 (ring YellowAxis1_02 has 120 tooth flanks = 60 teeth,
              sun YellowAxis1_09 40 flanks = 20 teeth, planet Axis1Planet.step OD 39.5 = (60-20)/2 = 20 teeth; planets not placed in the CAD)
  J2/J3     : belt 42 -> 72, planetary sun 16 / ring 60 (ring fixed, carrier out) = 1 + 60/16
  J4/J5     : same as J2/J3
Pairs (J2,J3) and (J4,J5) are each driven by two motors (A,B) through a bevel differential. ASSUMPTION: the differential
has no extra bevel gain: counted in the CAD (repeated tooth flanks, 2026-11-24) the meshing bevel pair YellowAxis45_10 / YellowAxis45_21 and YellowAxis23_10 are all 22 teeth, 22/22 = 1:1 (the earlier OD ratio 1.43-1.51 came from the hub/pulley included in the part bounding box). So one joint alone gets 2 x motor torque x ratio, and |tau_J2|+|tau_J3| <= that.
Motor: T-Motor U8 II Pro KV100, peak current 31 A (180 s) [uav-en.tmotor.com/2022/u_0311/786.html]; ODrive Kt = 8.27/KV.
Driver ODrive v3.6 56 V variant on a 48 V 20 A bus (decided 2026-11-24). No-load speed = KV * Vbus * 0.7 (modulation/back-EMF margin, assumption);
velocity limit = half of the no-load joint speed (headroom for load), assumption.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
KV, V_BUS, I_PEAK = 100.0, 48.0, 31.0
KT = 8.27 / KV
MOD, VEL_FRACTION = 0.7, 0.5
ETA_BELT, ETA_PLANET = 0.95, 0.90
w_motor = KV * V_BUS * MOD * 2 * math.pi / 60.0           # rad/s, no load
tau_motor = KT * I_PEAK                                    # N.m peak


def stage(name, ratio, eta, motors):
    return dict(name=name, ratio=ratio, eta=eta, motors=motors,
                effort_nm=motors * tau_motor * ratio * eta,
                noload_rad_s=w_motor / ratio,
                velocity_rad_s=VEL_FRACTION * w_motor / ratio)


planet = 1 + 60 / 16
data = {
    "J1": stage("Axis1 belt 42:113 + planetary 1+60/20", 113 / 42 * (1 + 60 / 20), ETA_BELT * ETA_PLANET, 1),
    "J23": stage("Axis23 belt 42:72 + planetary 4.75", 72 / 42 * planet, ETA_BELT * ETA_PLANET, 2),
    "J45": stage("Axis45 belt 42:72 + planetary 4.75", 72 / 42 * planet, ETA_BELT * ETA_PLANET, 2),
}
joint_map = {1: "J1", 2: "J23", 3: "J23", 4: "J45", 5: "J45"}
out = dict(inputs=dict(KV=KV, V_bus=V_BUS, I_peak_A=I_PEAK, Kt_Nm_A=KT, tau_motor_peak_Nm=tau_motor,
                       w_motor_noload_rad_s=w_motor, modulation=MOD, velocity_fraction=VEL_FRACTION,
                       eta_belt=ETA_BELT, eta_planetary=ETA_PLANET, differential_gain="1:1 (22T/22T counted in CAD)"),
           stages=data,
           joints={str(j): dict(effort=round(data[k]["effort_nm"], 2), velocity=round(data[k]["velocity_rad_s"], 2))
                   for j, k in joint_map.items()})
(HERE / "joint_limits_u8.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for j, v in out["joints"].items():
    print("joint", j, v)
