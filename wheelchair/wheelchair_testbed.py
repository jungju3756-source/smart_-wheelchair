# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Smart Wheelchair Virtual Testbed — 직선 코스 + 계단 낙상 방지
#
# ┌──────────────────────────────────────────────────────────────────────┐
# │  트랙 레이아웃 (상면도 XY)                                            │
# │                                                                      │
# │  Road      x=-2~5    직선 도로 플랫폼 (±1.5m)                       │
# │  Stairs    x=5~7     하강 계단 4단                                   │
# │                                                                      │
# │  ToF 센서 (VL53L5CX-class): 전방 0.15m, 높이 0.50m, 45° 하방 조준    │
# │    좌측 레이 절벽 → 오른쪽으로 피하며 전진                            │
# │    우측 레이 절벽 → 왼쪽으로 피하며 전진                              │
# │    중앙 레이 절벽 → 완전 정지 (낙상 방지)                             │
# └──────────────────────────────────────────────────────────────────────┘

import argparse
import math

import numpy as np
from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Smart Wheelchair Testbed")
parser.add_argument("--test", default=False, action="store_true")
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": False})

import carb
import omni.physx
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import GroundPlane
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
from isaacsim.robot.wheeled_robots.robots import WheeledRobot
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ── 1. World & Lighting ──────────────────────────────────────────────────────

my_world = World(stage_units_in_meters=1.0)
stage = omni.usd.get_context().get_stage()

distant_light = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/DistantLight"))
distant_light.CreateIntensityAttr(500)

# 카메라: S자 코스 전체 + 계단이 보이는 비스듬한 하이앵글
set_camera_view(
    eye=np.array([7.0, -12.0, 9.0]),
    target=np.array([7.0, 0.0, 0.0]),
    camera_prim_path="/OmniverseKit_Persp",
)

# ── 2. Physics Material ──────────────────────────────────────────────────────

platform_material = PhysicsMaterial(
    prim_path="/World/PhysicsMaterials/PlatformMaterial",
    name="platform_material",
    static_friction=0.7,
    dynamic_friction=0.6,
    restitution=0.0,
)
mat_path = platform_material.prim_path

# ── 3. Ground Plane (z=-1.5m) ────────────────────────────────────────────────

GroundPlane(prim_path="/World/GroundPlane", z_position=-1.5)

# ── 4. 플랫폼 생성 헬퍼 ──────────────────────────────────────────────────────

def _bind_physics(prim, mat_path):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        UsdShade.Material(stage.GetPrimAtPath(mat_path)),
        UsdShade.Tokens.weakerThanDescendants, "physics",
    )


def add_platform(name, x1, x2, y1, y2, z_top=0.0, thickness=0.20, color=(0.5, 0.5, 0.5)):
    """직육면체 플랫폼 슬래브."""
    zb = z_top - thickness
    pts = [
        Gf.Vec3f(x1, y1, zb), Gf.Vec3f(x2, y1, zb),
        Gf.Vec3f(x2, y2, zb), Gf.Vec3f(x1, y2, zb),
        Gf.Vec3f(x1, y1, z_top), Gf.Vec3f(x2, y1, z_top),
        Gf.Vec3f(x2, y2, z_top), Gf.Vec3f(x1, y2, z_top),
    ]
    indices = [
        3,2,1,0,  4,5,6,7,
        0,1,5,4,  1,2,6,5,
        2,3,7,6,  3,0,4,7,
    ]
    mesh = UsdGeom.Mesh.Define(stage, f"/World/Course/{name}")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    _bind_physics(mesh.GetPrim(), mat_path)


# ── 5. 코스 조립 (S자 대신 직선) ───────────────────────────────────────────────

STAIR_START  = 5.0
STAIR_STEP   = 0.20
STAIR_DEPTH  = 0.50
N_STAIRS     = 4
WIDE_HALF    = 1.5    # 코스 넓이 반폭

# 직선 평탄 도로 (출발점에서 계단 앞까지)
add_platform("StraightRoad", -2.0, STAIR_START, -WIDE_HALF, WIDE_HALF,
             color=(0.30, 0.70, 0.30))

# 하강 계단 4단
STAIR_COLORS = [
    (0.65, 0.65, 0.65), (0.52, 0.52, 0.52),
    (0.40, 0.40, 0.40), (0.28, 0.28, 0.28),
]
for step_idx in range(N_STAIRS):
    x1    = STAIR_START + step_idx * STAIR_DEPTH
    x2    = x1 + STAIR_DEPTH
    z_top = -(step_idx + 1) * STAIR_STEP
    add_platform(f"Stair{step_idx+1}", x1, x2, -WIDE_HALF, WIDE_HALF,
                 z_top=z_top, thickness=0.15,
                 color=STAIR_COLORS[step_idx])

FINISH_X = 8.0

print(f"[Course] Straight Road x=-2~{STAIR_START}m  "
      f"Stairs x={STAIR_START}~{STAIR_START+N_STAIRS*STAIR_DEPTH}m")

# ── 7. JetBot ────────────────────────────────────────────────────────────────

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    exit()

my_jetbot = my_world.scene.add(
    WheeledRobot(
        prim_path="/World/Jetbot",
        name="my_jetbot",
        wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
        create_robot=True,
        usd_path=assets_root_path + "/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd",
        position=np.array([-1.0, 0.0, 0.05]),
    )
)

my_controller = DifferentialController(
    name="simple_control", wheel_radius=0.03, wheel_base=0.1125
)

# ── 8. ToF 센서 모델 (VL53L5CX-class) ───────────────────────────────────────
#
#  마운트: 전방 0.15m, 높이 0.50m, 45° 하방 조준
#  FoV  : 수평 45° → 반각 22.5°로 좌·중·우 3-레이
#  범위 : 0.02 ~ 4.00m (spec)
#
#  정상 거리 (평지): sensor_z / sin(45°) = 0.55/0.707 ≈ 0.778m
#  절벽 임계값     : 정상 × 1.25 ≈ 0.973m

SENSOR_FWD   = 0.15
SENSOR_Z     = 0.50
SENSOR_TILT  = 45.0    # 도 (degree)
SENSOR_HFOV  = 45.0    # 수평 시야각 (spec)
SENSOR_RANGE = 4.00    # 최대 거리 (m, spec 400cm)

_sensor_world_z = 0.05 + SENSOR_Z               # ≈ 0.55m
NORMAL_DIST     = _sensor_world_z / math.sin(math.radians(SENSOR_TILT))
CLIFF_THRESH    = NORMAL_DIST * 1.25

print(f"[Sensor] 높이={_sensor_world_z:.2f}m  정상거리={NORMAL_DIST:.3f}m  "
      f"임계={CLIFF_THRESH:.3f}m  최대범위={SENSOR_RANGE}m")


def _rot_mat(orient):
    w, x, y, z = orient
    return np.array([
        [1-2*(y*y+z*z),  2*(x*y-z*w),    2*(x*z+y*w)  ],
        [2*(x*y+z*w),    1-2*(x*x+z*z),  2*(y*z-x*w)  ],
        [2*(x*z-y*w),    2*(y*z+x*w),    1-2*(x*x+y*y)],
    ])


def _ray(sensor_pos, R, tilt_deg, lat_deg):
    """단일 ToF 레이캐스트."""
    t = math.radians(tilt_deg)
    l = math.radians(lat_deg)
    ld = np.array([math.cos(t)*math.cos(l),
                   math.cos(t)*math.sin(l),
                   -math.sin(t)])
    wd = R @ ld
    wd /= np.linalg.norm(wd)
    hit = omni.physx.get_physx_scene_query_interface().raycast_closest(
        tuple(float(v) for v in sensor_pos),
        tuple(float(v) for v in wd),
        SENSOR_RANGE,
    )
    return (hit["hit"], hit["distance"] if hit["hit"] else SENSOR_RANGE)


def tof_sensor(robot_pos, robot_orient):
    """
    FoV 내 좌(+22.5°)·중(0°)·우(-22.5°) 3-ray ToF 센서.
    반환: (left_cliff, center_cliff, right_cliff), (ld, cd, rd)
    """
    R  = _rot_mat(robot_orient)
    sp = robot_pos + R @ np.array([SENSOR_FWD, 0.0, SENSOR_Z])
    h  = SENSOR_HFOV / 2.0

    results = []
    for lat in (+h, 0.0, -h):
        ok, d = _ray(sp, R, SENSOR_TILT, lat)
        results.append(((not ok) or (d > CLIFF_THRESH), d))

    (lc, ld), (cc, cd), (rc, rd) = results
    return (lc, cc, rc), (ld, cd, rd)


# ── 9. Simulation Loop ────────────────────────────────────────────────────────

BASE_SPEED = 10.0 / 3.6   # 10 km/h = 2.778 m/s

my_world.reset()
i, reset_needed = 0, False

while simulation_app.is_running():
    my_world.step(render=True)

    if my_world.is_stopped() and not reset_needed:
        reset_needed = True

    if my_world.is_playing():
        if reset_needed:
            my_world.reset()
            my_controller.reset()
            reset_needed, i = False, 0

        pos, orient = my_jetbot.get_world_pose()

        (lc, cc, rc), (ld, cd, rd) = tof_sensor(pos, orient)

        # ── 주행 제어 ────────────────────────────────────────────────────────
        #  우선순위:
        #  1. 완주             → 정지
        #  2. 중앙 절벽 (정면) → 완전 정지 ★ 낙상 방지
        #  3. 양쪽 절벽        → 완전 정지
        #  4. 왼쪽 절벽        → 오른쪽으로 피하며 전진
        #  5. 오른쪽 절벽      → 왼쪽으로 피하며 전진
        #  6. 정상             → 직진

        if pos[0] > FINISH_X:
            cmd    = [0.0, 0.0];                         action = "완주"
        elif cc:
            cmd    = [0.0, 0.0];                         action = "■ 정면절벽 → 정지"
        elif lc and rc:
            cmd    = [0.0, 0.0];                         action = "■ 양쪽절벽 → 정지"
        elif lc:
            cmd    = [BASE_SPEED*0.5, -math.pi/6];       action = "← 좌절벽→오른쪽 회피"
        elif rc:
            cmd    = [BASE_SPEED*0.5, +math.pi/6];       action = "→ 우절벽→왼쪽 회피"
        else:
            cmd    = [BASE_SPEED, 0.0];                  action = "▶ 직진"

        my_jetbot.apply_wheel_actions(my_controller.forward(command=cmd))

        if i % 120 == 0:
            # 현재 구간 판단
            px = pos[0]
            section = ("0-Road" if px < STAIR_START else "1-Stairs")
            road_info = ""

            # 계단까지 남은 거리 (전지적 시점 디버깅 정보)
            dist_to_stair = STAIR_START - px
            if dist_to_stair > 0:
                stair_info = f"  계단까지={dist_to_stair:+.2f}m"
            else:
                stair_info = f"  계단진입={-dist_to_stair:.2f}m"

            sl = f"{'CLIFF':6}" if lc else f"{ld:.3f}m"
            sc = f"{'CLIFF':6}" if cc else f"{cd:.3f}m"
            sr = f"{'CLIFF':6}" if rc else f"{rd:.3f}m"
            print(f"[{i:5d}] {section:<10}  pos=({pos[0]:.1f},{pos[1]:.2f}){stair_info}  "
                  f"L={sl} C={sc} R={sr}{road_info}  | {action}")

        i += 1

    if args.test:
        break

my_world.stop()
simulation_app.close()
