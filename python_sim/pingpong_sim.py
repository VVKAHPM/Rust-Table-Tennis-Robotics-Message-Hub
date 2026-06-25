"""Minimal MuJoCo ping-pong sandbox for the Rust robotics project.

This first version keeps the simulation intentionally small:
- a table, a ball, and a simplified rackets-as-sites setup
- ZMQ PUB for `ball/state` and `robot/state`
- optional ZMQ SUB for `robot/command`

The goal is to provide a stable Python side that Rust can subscribe to
without committing to a full arm-IK or URDF integration yet.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np
try:
    import zmq
except ModuleNotFoundError:  # pragma: no cover - depends on local Python env
    zmq = None


DEFAULT_ENDPOINT_BALL = "tcp://127.0.0.1:5566"
DEFAULT_ENDPOINT_ROBOT = "tcp://127.0.0.1:5567"
DEFAULT_ENDPOINT_COMMAND = "tcp://127.0.0.1:5568"
SCRIPT_DIR = Path(__file__).resolve().parent
PADDLE_MESH_DIR = (SCRIPT_DIR / "assets" / "g1_paddle").as_posix()
PADDLE_HALF_EXTENTS = np.array([0.08, 0.01, 0.08], dtype=np.float64)
BALL_RADIUS = 0.02
PADDLE_CONTACT_COOLDOWN_S = 0.12
PADDLE_CONTACT_DISTANCE = 0.18
PADDLE_CENTER_OFFSET = np.array([0.06, 0.0, 0.0], dtype=np.float64)
PADDLE_NORMAL_LOCAL = np.array([0.0, 1.0, 0.0], dtype=np.float64)
PADDLE_RESTITUTION = 0.82
PADDLE_TANGENT_KEEP = 0.96
PADDLE_VELOCITY_GAIN = 1.0
PADDLE_MIN_OUT_SPEED_X = 1.5
PADDLE_SEPARATION = 0.035
PADDLE_RELEASE_DISTANCE = 0.24


@dataclass
class Vec3:
    x: float
    y: float
    z: float

    def to_dict(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y), "z": float(self.z)}


@dataclass
class BallState:
    position: Vec3
    velocity: Vec3


@dataclass
class RobotState:
    position: Vec3


@dataclass
class ServeConfig:
    mode: str
    seed: int
    reset_x: float
    reset_y_min: float
    reset_y_max: float
    reset_z: float
    speed_x_min: float
    speed_x_max: float
    speed_y_min: float
    speed_y_max: float
    speed_z_min: float
    speed_z_max: float


@dataclass
class PaddleCommand:
    target_pos: np.ndarray
    target_velocity: np.ndarray


def now_ms() -> int:
    return int(time.time() * 1000)


def envelope(topic: str, seq_id: int, payload: dict) -> dict:
    return {
        "topic": topic,
        "seq_id": int(seq_id),
        "timestamp_ms": now_ms(),
        "payload": payload,
    }


def make_model() -> mujoco.MjModel:
    xml = f"""
    <mujoco model="pingpong_sandbox">
      <compiler angle="degree" coordinate="local" meshdir="{PADDLE_MESH_DIR}"/>
      <option timestep="0.005" gravity="0 0 -9.81"/>
      <asset>
        <material name="paddle_material" rgba="0.14 0.14 0.16 1"/>
        <mesh name="pingpang_Link" file="pingpang_Link.STL"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" size="3 3 0.01" rgba="0.2 0.2 0.2 1"/>
        <geom name="table" type="box" pos="0 0 0.76" size="1.37 0.76 0.02" rgba="0.1 0.3 0.7 1"/>
        <geom name="net" type="box" pos="0 0 0.835" size="0.012 0.78 0.075" rgba="0.9 0.9 0.9 0.5"/>
        <body name="ball" pos="-0.8 0 1.15">
          <freejoint name="ball_joint"/>
          <geom name="ball_geom" type="sphere" size="0.02" mass="0.0027" rgba="1 0.6 0.1 1"/>
        </body>
        <body name="paddle" mocap="true" pos="1.4 0 0.95">
          <geom
            name="paddle_geom"
            type="mesh"
            mesh="pingpang_Link"
            material="paddle_material"
            contype="0"
            conaffinity="0"/>
          <site name="paddle_center" pos="0.06 0 0" size="0.01" rgba="1 1 1 0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def sample_ball_reset(rng: np.random.Generator, cfg: ServeConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.mode == "fixed":
        pos = np.array([cfg.reset_x, 0.0, cfg.reset_z], dtype=np.float64)
        vel = np.array([5.5, 0.2, 1.0], dtype=np.float64)
        return pos, vel

    pos = np.array(
        [
            cfg.reset_x,
            rng.uniform(cfg.reset_y_min, cfg.reset_y_max),
            cfg.reset_z,
        ],
        dtype=np.float64,
    )
    vel = np.array(
        [
            rng.uniform(cfg.speed_x_min, cfg.speed_x_max),
            rng.uniform(cfg.speed_y_min, cfg.speed_y_max),
            rng.uniform(cfg.speed_z_min, cfg.speed_z_max),
        ],
        dtype=np.float64,
    )
    return pos, vel


def reset_ball(data: mujoco.MjData, rng: np.random.Generator, cfg: ServeConfig) -> None:
    pos, vel = sample_ball_reset(rng, cfg)
    data.qpos[:7] = np.array([pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qvel[:6] = np.array([vel[0], vel[1], vel[2], 0.0, 0.0, 0.0], dtype=np.float64)


def make_context():
    if zmq is None:
        raise RuntimeError("pyzmq is not installed. Run: pip install -r python_sim/requirements.txt")
    return zmq.Context.instance()


def publish_json(socket: zmq.Socket, data: dict) -> None:
    socket.send_string(json.dumps(data, ensure_ascii=True))


def read_command(socket: zmq.Socket) -> Optional[dict]:
    try:
        if socket.poll(timeout=0):
            return json.loads(socket.recv_string(flags=zmq.NOBLOCK))
    except zmq.Again:
        return None
    return None


def clamp(v: np.ndarray, limit: float) -> np.ndarray:
    speed = float(np.linalg.norm(v))
    if speed <= limit or speed <= 1e-9:
        return v
    return v * (limit / speed)


def quat_wxyz_from_rotation_matrix(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat) + 1e-9
    return quat


def paddle_fixed_quat_wxyz() -> np.ndarray:
    # Rotate 90 degrees around Z so the paddle's local +Y faces world -X.
    x_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rot = np.column_stack((x_axis, y_axis, z_axis))
    return quat_wxyz_from_rotation_matrix(rot)


def configure_viewer(viewer) -> None:
    viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    viewer.cam.distance = 3.6
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -18.0


def ball_state_from_data(data: mujoco.MjData) -> BallState:
    return BallState(
        position=Vec3(*data.qpos[0:3].tolist()),
        velocity=Vec3(*data.qvel[0:3].tolist()),
    )


def robot_state_from_data(data: mujoco.MjData) -> RobotState:
    paddle_site = data.site("paddle_center")
    return RobotState(position=Vec3(*paddle_site.xpos.tolist()))


def paddle_command_default() -> PaddleCommand:
    return PaddleCommand(
        target_pos=np.array([1.4, 0.0, 1.0], dtype=np.float64),
        target_velocity=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )


def paddle_state(data: mujoco.MjData, previous_pos: Optional[np.ndarray], dt: float):
    paddle_site = data.site("paddle_center")
    pos = np.array(paddle_site.xpos, dtype=np.float64)
    if previous_pos is None:
        vel = np.zeros(3, dtype=np.float64)
    else:
        vel = (pos - previous_pos) / max(dt, 1e-6)
    xmat = np.array(paddle_site.xmat, dtype=np.float64).reshape(3, 3)
    normal = xmat @ PADDLE_NORMAL_LOCAL
    norm = float(np.linalg.norm(normal))
    if norm > 1.0e-6:
        normal = normal / norm
    else:
        normal = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    return pos, vel, normal


def apply_simple_ball_bounce(data: mujoco.MjData) -> None:
    pos = np.array(data.qpos[0:3], dtype=np.float64)
    vel = np.array(data.qvel[0:3], dtype=np.float64)

    if pos[2] < 0.02 and vel[2] < 0.0:
        pos[2] = 0.02
        vel[2] = -vel[2] * 0.85
        vel[0] *= 0.98
        vel[1] *= 0.98

    table_top = 0.76 + 0.02 + 0.02
    on_table = abs(pos[0]) <= 1.37 and abs(pos[1]) <= 0.76
    if on_table and pos[2] <= table_top and vel[2] < 0.0:
        pos[2] = table_top
        vel[0] *= 0.92
        vel[1] *= 0.97
        vel[2] = -vel[2] * 0.88

    data.qpos[0:3] = pos
    data.qvel[0:3] = clamp(vel, 18.0)


def maybe_reset_ball(data: mujoco.MjData, rng: np.random.Generator, cfg: ServeConfig) -> None:
    pos = data.qpos[0:3]
    vel = data.qvel[0:3]
    if pos[2] < -0.2 or abs(pos[0]) > 3.0 or abs(pos[1]) > 2.0 or np.linalg.norm(vel) < 0.2:
        reset_ball(data, rng, cfg)


def parse_command(command: Optional[dict]) -> Optional[PaddleCommand]:
    if not command:
        return None
    payload = command.get("payload", {})
    if "RobotCommand" in payload:
        payload = payload["RobotCommand"]
    target = payload.get("target_hit", {})
    target_velocity = payload.get("target_velocity", {})
    if not isinstance(target, dict):
        return None
    x = float(target.get("x", 1.4))
    y = float(target.get("y", 0.0))
    z = float(target.get("z", 1.0))
    vx = float(target_velocity.get("x", 0.0)) if isinstance(target_velocity, dict) else 0.0
    vy = float(target_velocity.get("y", 0.0)) if isinstance(target_velocity, dict) else 0.0
    vz = float(target_velocity.get("z", 0.0)) if isinstance(target_velocity, dict) else 0.0
    return PaddleCommand(
        target_pos=np.array([x, y, z], dtype=np.float64),
        target_velocity=np.array([vx, vy, vz], dtype=np.float64),
    )


def apply_paddle_pose(data: mujoco.MjData, paddle_cmd: PaddleCommand) -> None:
    body_id = mujoco.mj_name2id(data.model, mujoco.mjtObj.mjOBJ_BODY, "paddle")
    mocap_id = data.model.body_mocapid[body_id]
    if mocap_id >= 0:
        data.mocap_pos[mocap_id] = paddle_cmd.target_pos
        data.mocap_quat[mocap_id] = paddle_fixed_quat_wxyz()


def apply_paddle_bounce(
    data: mujoco.MjData,
    paddle_pos: np.ndarray,
    paddle_vel: np.ndarray,
    paddle_normal: np.ndarray,
    last_paddle_hit_time: float,
    sim_time: float,
    can_hit: bool,
) -> tuple[float, Optional[str], bool]:
    if sim_time - last_paddle_hit_time < PADDLE_CONTACT_COOLDOWN_S:
        return last_paddle_hit_time, None, can_hit

    ball_pos = np.array(data.qpos[0:3], dtype=np.float64)
    ball_vel = np.array(data.qvel[0:3], dtype=np.float64)
    rel = ball_pos - paddle_pos
    distance = float(np.linalg.norm(rel))
    if not can_hit:
        if distance > PADDLE_RELEASE_DISTANCE:
            return last_paddle_hit_time, None, True
        return last_paddle_hit_time, None, False

    if distance > PADDLE_CONTACT_DISTANCE:
        return last_paddle_hit_time, None, True

    rel_vel = ball_vel - PADDLE_VELOCITY_GAIN * paddle_vel
    normal_speed = float(np.dot(rel_vel, paddle_normal))
    if normal_speed > 0.0:
        paddle_normal = -paddle_normal
        normal_speed = -normal_speed
    if normal_speed > -0.05:
        debug = (
            f"near miss: t={sim_time:.3f} dist={distance:.3f} "
            f"normal_speed={normal_speed:.3f} ball=({ball_pos[0]:.3f},{ball_pos[1]:.3f},{ball_pos[2]:.3f}) "
            f"paddle=({paddle_pos[0]:.3f},{paddle_pos[1]:.3f},{paddle_pos[2]:.3f})"
        )
        return last_paddle_hit_time, debug, True

    rel_vel_normal = normal_speed * paddle_normal
    rel_vel_tangent = rel_vel - rel_vel_normal
    outgoing_vel = (
        PADDLE_VELOCITY_GAIN * paddle_vel
        + PADDLE_TANGENT_KEEP * rel_vel_tangent
        - PADDLE_RESTITUTION * rel_vel_normal
    )
    outgoing_vel[0] = min(float(outgoing_vel[0]), -PADDLE_MIN_OUT_SPEED_X)
    data.qvel[0:3] = clamp(outgoing_vel, 18.0)
    data.qpos[0:3] = paddle_pos + paddle_normal * PADDLE_SEPARATION
    debug = (
        f"HIT: t={sim_time:.3f} dist={distance:.3f} "
        f"normal_speed={normal_speed:.3f} out_v=({data.qvel[0]:.3f},{data.qvel[1]:.3f},{data.qvel[2]:.3f})"
    )
    return sim_time, debug, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ball-pub", default=DEFAULT_ENDPOINT_BALL)
    parser.add_argument("--robot-pub", default=DEFAULT_ENDPOINT_ROBOT)
    parser.add_argument("--command-sub", default=DEFAULT_ENDPOINT_COMMAND)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-zmq", action="store_true")
    parser.add_argument("--serve-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset-x", type=float, default=-0.8)
    parser.add_argument("--reset-y-min", type=float, default=-0.35)
    parser.add_argument("--reset-y-max", type=float, default=0.35)
    parser.add_argument("--reset-z", type=float, default=1.15)
    parser.add_argument("--speed-x-min", type=float, default=4.5)
    parser.add_argument("--speed-x-max", type=float, default=6.5)
    parser.add_argument("--speed-y-min", type=float, default=-0.8)
    parser.add_argument("--speed-y-max", type=float, default=0.8)
    parser.add_argument("--speed-z-min", type=float, default=0.5)
    parser.add_argument("--speed-z-max", type=float, default=1.8)
    args = parser.parse_args()

    serve_cfg = ServeConfig(
        mode=args.serve_mode,
        seed=args.seed,
        reset_x=args.reset_x,
        reset_y_min=args.reset_y_min,
        reset_y_max=args.reset_y_max,
        reset_z=args.reset_z,
        speed_x_min=args.speed_x_min,
        speed_x_max=args.speed_x_max,
        speed_y_min=args.speed_y_min,
        speed_y_max=args.speed_y_max,
        speed_z_min=args.speed_z_min,
        speed_z_max=args.speed_z_max,
    )
    rng = np.random.default_rng(serve_cfg.seed)

    model = make_model()
    data = mujoco.MjData(model)
    reset_ball(data, rng, serve_cfg)
    mujoco.mj_forward(model, data)

    if args.no_zmq:
        ball_pub = None
        robot_pub = None
        command_sub = None
    else:
        context = make_context()
        ball_pub = context.socket(zmq.PUB)
        ball_pub.bind(args.ball_pub)
        robot_pub = context.socket(zmq.PUB)
        robot_pub.bind(args.robot_pub)
        command_sub = context.socket(zmq.SUB)
        command_sub.connect(args.command_sub)
        command_sub.subscribe(b"")

    seq_ball = 0
    seq_robot = 0
    last_log = time.time()
    last_serve_log = 0.0
    last_debug_log_time = -10.0
    last_paddle_hit_time = -10.0
    previous_paddle_pos: Optional[np.ndarray] = None
    paddle_can_hit = True
    paddle_cmd = paddle_command_default()

    viewer_ctx = mujoco.viewer.launch_passive(model, data) if not args.headless else None
    if viewer_ctx is not None:
        configure_viewer(viewer_ctx)
    try:
        while True:
            step_start = time.time()
            if command_sub is not None:
                command = read_command(command_sub)
                parsed = parse_command(command)
                if parsed is not None:
                    paddle_cmd = parsed

            apply_paddle_pose(data, paddle_cmd)
            mujoco.mj_forward(model, data)
            paddle_pos, paddle_vel, paddle_normal = paddle_state(
                data, previous_paddle_pos, model.opt.timestep
            )
            previous_paddle_pos = paddle_pos.copy()

            mujoco.mj_step(model, data)
            apply_simple_ball_bounce(data)
            last_paddle_hit_time, bounce_debug, paddle_can_hit = apply_paddle_bounce(
                data,
                paddle_pos,
                paddle_vel,
                paddle_normal,
                last_paddle_hit_time,
                float(data.time),
                paddle_can_hit,
            )
            pre_reset_pos = np.array(data.qpos[0:3], copy=True)
            maybe_reset_ball(data, rng, serve_cfg)
            mujoco.mj_forward(model, data)

            ball = ball_state_from_data(data)
            robot = robot_state_from_data(data)
            if ball_pub is not None:
                publish_json(
                    ball_pub,
                    envelope(
                        "ball/state",
                        seq_ball,
                        {
                            "BallState": {
                                "position": ball.position.to_dict(),
                                "velocity": ball.velocity.to_dict(),
                            }
                        },
                    ),
                )
            if robot_pub is not None:
                publish_json(
                    robot_pub,
                    envelope(
                        "robot/state",
                        seq_robot,
                        {"RobotState": {"position": robot.position.to_dict()}},
                    ),
                )
            seq_ball += 1
            seq_robot += 1

            if viewer_ctx is not None:
                viewer_ctx.sync()

            now = time.time()
            if now - last_log > 1.0:
                print(
                    f"ball pos=({ball.position.x:.3f}, {ball.position.y:.3f}, {ball.position.z:.3f}) "
                    f"vel=({ball.velocity.x:.3f}, {ball.velocity.y:.3f}, {ball.velocity.z:.3f})"
                )
                last_log = now
            if now - last_serve_log > 0.2 and np.linalg.norm(pre_reset_pos - data.qpos[0:3]) > 0.5:
                print(
                    f"new ball: pos=({ball.position.x:.3f}, {ball.position.y:.3f}, {ball.position.z:.3f}) "
                    f"vel=({ball.velocity.x:.3f}, {ball.velocity.y:.3f}, {ball.velocity.z:.3f})"
                )
                last_serve_log = now
            if bounce_debug is not None:
                is_hit = bounce_debug.startswith("HIT:")
                if is_hit or float(data.time) - last_debug_log_time > 0.15:
                    print(bounce_debug)
                    last_debug_log_time = float(data.time)

            sleep_s = model.opt.timestep - (time.time() - step_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()


if __name__ == "__main__":
    main()
