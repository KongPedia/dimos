#!/usr/bin/env python3
# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Headless Unitree Go2 navigation control for Jetson.

This script runs the native Go2 navigation stack without the web UI and lets you
control goal navigation / frontier exploration from the terminal.

Usage:
    export ROBOT_IP=10.2.80.101
    python scripts/go2_headless_nav.py --robot-ip "$ROBOT_IP" \
        --navigation-voxel-size 0.2 --planner-robot-speed 0.7
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from typing import Any

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

try:
    from battlebang_go2.adapters.uart import HpReading, UartSupervisor, UartTransport

    BATTLEBANG_UART_AVAILABLE = True
    BATTLEBANG_UART_IMPORT_ERROR: Exception | None = None
except Exception as exc:
    BATTLEBANG_UART_AVAILABLE = False
    BATTLEBANG_UART_IMPORT_ERROR = exc

from dimos.constants import (
    DEFAULT_CAPACITY_COLOR_IMAGE,
    DEFAULT_CAPACITY_OCCUPANCY_GRID,
    DEFAULT_CAPACITY_POINTCLOUD,
)
from dimos.core.blueprints import autoconnect
from dimos.core.transport import pSHMTransport
from dimos.localization import LocalizationModule, localization_module
from dimos.mapping.costmapper import CostMapper, cost_mapper
from dimos.mapping.pointclouds.occupancy import GeneralOccupancyConfig
from dimos.mapping.voxels import voxel_mapper
from dimos.msgs.geometry_msgs import PoseStamped, Quaternion, Twist, Vector3
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.msgs.sensor_msgs import Image, PointCloud2
from dimos.navigation.frontier_exploration.wavefront_frontier_goal_selector import (
    WavefrontFrontierExplorer,
    wavefront_frontier_explorer,
)
from dimos.navigation.replanning_a_star.module import (
    ReplanningAStarPlanner,
    replanning_a_star_planner,
)
from dimos.web.websocket_vis.websocket_vis_module import WebsocketVisModule, websocket_vis
from dimos.protocol import pubsub
from dimos.robot.unitree.go2.connection import GO2Connection, go2_connection
from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD


JETSON_TRANSPORTS = {
    ("lidar", PointCloud2): pSHMTransport(
        "lidar", default_capacity=DEFAULT_CAPACITY_POINTCLOUD
    ),
    ("color_image", Image): pSHMTransport(
        "color_image", default_capacity=DEFAULT_CAPACITY_COLOR_IMAGE
    ),
    ("global_map", PointCloud2): pSHMTransport(
        "global_map", default_capacity=DEFAULT_CAPACITY_POINTCLOUD
    ),
    ("global_costmap", OccupancyGrid): pSHMTransport(
        "global_costmap", default_capacity=DEFAULT_CAPACITY_OCCUPANCY_GRID
    ),
}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _execute_dead_action(
    navigator: ReplanningAStarPlanner,
    explorer: WavefrontFrontierExplorer,
    connection: GO2Connection,
) -> dict[str, Any]:
    cancelled = navigator.cancel_goal()
    explore_stopped = explorer.stop_exploration()
    damp_result = connection.publish_request(
        RTC_TOPIC["SPORT_MOD"],
        {"api_id": SPORT_CMD["Damp"]},
    )
    stop_result = connection.move(Twist.zero())
    return {
        "cancelled": cancelled,
        "explore_stopped": explore_stopped,
        "damp_result": damp_result,
        "stop_result": stop_result,
    }


def _execute_restart_action(
    connection: GO2Connection,
    latest_hp: list[float | None],
    dead_latched: list[bool],
    zero_blocked_until_positive: list[bool],
    hp_monitor: tuple[threading.Event, threading.Thread, list[float | None]] | None,
) -> dict[str, Any]:
    dead_latched[0] = False
    latest_hp[0] = None
    zero_blocked_until_positive[0] = True

    payload_sent = False
    if hp_monitor is not None:
        try:
            _, _, _ = hp_monitor
            supervisor = UartSupervisor(
                transport=UartTransport(
                    device=os.getenv("UART_DEVICE", "/dev/ttyTHS1"),
                    baud=_env_int("UART_BAUD", 115200),
                )
            )
            supervisor.start()
            supervisor.ensure_connected(time.time_ns())
            payload_sent = supervisor.try_send("2")
            supervisor.stop()
        except Exception:
            payload_sent = False

    recovery_result = connection.publish_request(
        RTC_TOPIC["SPORT_MOD"],
        {"api_id": SPORT_CMD["RecoveryStand"]},
    )
    return {
        "dead_lock_cleared": True,
        "hp_reset_payload_sent": payload_sent,
        "recovery_result": recovery_result,
    }


def _start_hp_monitor(
    navigator: ReplanningAStarPlanner,
    explorer: WavefrontFrontierExplorer,
    connection: GO2Connection,
    dead_latched: list[bool],
    zero_blocked_until_positive: list[bool],
) -> tuple[threading.Event, threading.Thread, list[float | None]] | None:
    if not _env_bool("UART_ENABLED", False):
        return None

    if not BATTLEBANG_UART_AVAILABLE:
        print(
            "[warn] UART_ENABLED is true but BattleBang UART adapter is unavailable. "
            f"Import error: {BATTLEBANG_UART_IMPORT_ERROR}",
            flush=True,
        )
        return None

    device = os.getenv("UART_DEVICE")
    if not device:
        print("[warn] UART_ENABLED is true but UART_DEVICE is not set.", flush=True)
        return None

    baud = _env_int("UART_BAUD", 115200)
    stop_event = threading.Event()
    supervisor = UartSupervisor(transport=UartTransport(device=device, baud=baud))
    latest_hp: list[float | None] = [None]

    def _worker() -> None:
        supervisor.start()
        try:
            while not stop_event.is_set():
                for event in supervisor.poll(time.time_ns()):
                    if not isinstance(event, HpReading):
                        continue

                    hp = float(event.value)
                    latest_hp[0] = hp

                    if hp > 0.0:
                        zero_blocked_until_positive[0] = False

                    if (
                        hp <= 0.0
                        and not dead_latched[0]
                        and not zero_blocked_until_positive[0]
                    ):
                        dead_latched[0] = True
                        print("[HP] zero detected -> executing dead action", flush=True)
                        try:
                            result = _execute_dead_action(navigator, explorer, connection)
                            print(f"[HP] dead action result={result}", flush=True)
                        except Exception as exc:
                            print(f"[warn] dead action failed: {exc}", flush=True)
                stop_event.wait(0.05)
        finally:
            supervisor.stop()

    thread = threading.Thread(target=_worker, daemon=True, name="HpMonitor")
    thread.start()
    print(f"[HP] monitoring UART device={device} baud={baud}", flush=True)
    return stop_event, thread, latest_hp


def _resolve_voxel_device(requested_device: str) -> str:
    if not requested_device.upper().startswith("CUDA"):
        return requested_device

    try:
        import open3d.core as o3c  # type: ignore[import-untyped]
    except Exception:
        print("[warn] Open3D import failed. Falling back to CPU:0 for voxel mapper.")
        return "CPU:0"

    if not o3c.cuda.is_available():
        print(
            "[warn] Open3D CUDA backend is not available. "
            "VoxelGridMapper will run on CPU:0."
        )
        return "CPU:0"

    return requested_device


def _pose_from_xy_yaw(x: float, y: float, yaw_deg: float) -> PoseStamped:
    yaw_rad = math.radians(yaw_deg)
    orientation = Quaternion.from_euler(Vector3(0.0, 0.0, yaw_rad))
    return PoseStamped(
        frame_id="world",
        position=(x, y, 0.0),
        orientation=orientation,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Headless Go2 navigation terminal control")
    parser.add_argument("--robot-ip", required=True, help="Unitree Go2 IP address")
    parser.add_argument(
        "--unitree-connection",
        choices=["webrtc", "webrtc-rs", "replay", "mujoco", "ros"],
        default="webrtc-rs",
        help="Backend used for the Unitree connection",
    )
    parser.add_argument(
        "--n-workers",
        "--n-dask-workers",
        dest="n_workers",
        type=int,
        default=2,
        help="Worker processes",
    )
    parser.add_argument(
        "--memory-limit",
        "--dask-memory-limit",
        dest="memory_limit",
        type=str,
        default="2GiB",
        help="Worker memory limit hint",
    )
    parser.add_argument("--planner-robot-speed", type=float, default=None)
    parser.add_argument(
        "--viewer",
        choices=["rerun-web", "rerun", "none", "foxglove"],
        default="rerun-web",
        help="Visualization backend / command-center mode",
    )
    parser.add_argument(
        "--auto-explore",
        action="store_true",
        help="Start frontier exploration automatically after startup",
    )
    parser.add_argument("--navigation-voxel-size", type=float, default=0.05)
    parser.add_argument(
        "--map-publish-interval",
        type=float,
        default=0.2,
        help="Seconds between global_map publishes (0 = every frame)",
    )
    parser.add_argument(
        "--costmap-update-interval",
        type=float,
        default=0.1,
        help="Seconds between costmap updates (0 = every map update)",
    )
    parser.add_argument("--goal-timeout", type=float, default=10.0)
    parser.add_argument("--voxel-device", default="CUDA:0", help="Voxel mapper device")
    parser.add_argument("--skip-recovery", action="store_true", help="Skip recovery stand on startup")
    parser.add_argument("--mqtt-broker", type=str, default=None, help="MQTT broker host (enables MQTT mode)")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--robot-id", type=str, default="go2_02", help="Robot ID for MQTT topics")
    parser.add_argument("--map-path", type=str, default=None, help="Path to saved map (yaml/png/npy) for localization")
    parser.add_argument(
        "--use-saved-map-as-global-costmap",
        action="store_true",
        help="Use --map-path occupancy as planner/web global_costmap instead of live LiDAR-built costmap",
    )
    parser.add_argument("--enable-localization", action="store_true", help="Enable localization against saved map")
    parser.add_argument("--initial-pose-x", type=float, default=0.0, help="Initial X position for localization")
    parser.add_argument("--initial-pose-y", type=float, default=0.0, help="Initial Y position for localization")
    parser.add_argument("--initial-pose-yaw", type=float, default=0.0, help="Initial yaw for localization (radians)")
    parser.add_argument("--mujoco-spawn-x", type=float, default=None, help="MuJoCo spawn X (overrides initial-pose-x for sim spawn)")
    parser.add_argument("--mujoco-spawn-y", type=float, default=None, help="MuJoCo spawn Y (overrides initial-pose-y for sim spawn)")
    parser.add_argument("--mujoco-spawn-yaw", type=float, default=None, help="MuJoCo spawn yaw (overrides initial-pose-yaw for sim spawn)")
    return parser


def _print_help() -> None:
    print("\nCommands:")
    print("  goal <x> <y> [yaw_deg]     # send navigation goal (default yaw=0)")
    print("  explore start              # start frontier exploration")
    print("  explore stop               # stop frontier exploration")
    print("  explore status             # print exploration status")
    print("  save_map <path>            # save latest global costmap to yaml/png/npy")
    print("  hp                         # print latest HP value from ESP/UART")
    print("  localization               # print localization state")
    print("  state                      # print planner state")
    print("  cancel                     # cancel current goal")
    print("  dead                       # cancel nav/explore and run dead action")
    print("  damp                       # send Unitree damp command directly")
    print("  restart                    # clear dead lock, send HP reset, run recovery")
    print("  recovery                   # run recovery stand (unlock robot)")
    print("  standup                    # make robot stand up")
    print("  liedown                    # make robot lie down")
    print("  help                       # show commands")
    print("  quit                       # stop and exit\n")


def _handle_goal_command(parts: list[str], navigator: ReplanningAStarPlanner) -> None:
    if len(parts) not in {3, 4}:
        print("usage: goal <x> <y> [yaw_deg]")
        return

    x = float(parts[1])
    y = float(parts[2])
    yaw_deg = float(parts[3]) if len(parts) == 4 else 0.0
    goal = _pose_from_xy_yaw(x, y, yaw_deg)
    accepted = navigator.set_goal(goal)
    print(f"goal accepted={accepted} -> ({x:.3f}, {y:.3f}, yaw={yaw_deg:.1f}deg)")


def _handle_explore_command(parts: list[str], explorer: WavefrontFrontierExplorer) -> None:
    if len(parts) != 2:
        print("usage: explore <start|stop|status>")
        return

    action = parts[1].lower()
    if action == "start":
        print(f"explore started={explorer.explore()}")
        return
    if action == "stop":
        print(f"explore stopped={explorer.stop_exploration()}")
        return
    if action == "status":
        print(f"explore active={explorer.is_exploration_active()}")
        return

    print("usage: explore <start|stop|status>")


def _handle_robot_command(parts: list[str], connection: GO2Connection) -> None:
    if len(parts) != 1:
        print(f"usage: {parts[0]}")
        return

    cmd = parts[0].lower()
    if cmd == "recovery":
        print("[INFO] Running recovery stand to unlock robot...")
        result = connection.publish_request(
            RTC_TOPIC["SPORT_MOD"],
            {"api_id": 1006}  # RecoveryStand
        )
        print(f"recovery result={result}")
        time.sleep(1.0)
        return

    if cmd == "standup":
        print("[INFO] Making robot stand up...")
        result = connection.standup()
        print(f"standup result={result}")
        return

    if cmd == "liedown":
        print("[INFO] Making robot lie down...")
        result = connection.liedown()
        print(f"liedown result={result}")
        return

    if cmd == "damp":
        print("[INFO] Sending damp command...")
        result = connection.publish_request(
            RTC_TOPIC["SPORT_MOD"],
            {"api_id": SPORT_CMD["Damp"]},
        )
        print(f"damp result={result}")
        return


def _handle_dead_command(
    parts: list[str],
    navigator: ReplanningAStarPlanner,
    explorer: WavefrontFrontierExplorer,
    connection: GO2Connection,
) -> None:
    if len(parts) != 1:
        print("usage: dead")
        return

    result = _execute_dead_action(navigator, explorer, connection)
    print(f"dead {result}")


def _handle_save_map_command(parts: list[str], costmapper: CostMapper | None) -> None:
    if len(parts) != 2:
        print("usage: save_map <path>")
        return

    if costmapper is None:
        print("save_map unavailable: CostMapper instance not found")
        return

    path = parts[1]
    if not costmapper.has_latest_costmap():
        print("No latest costmap available yet. Move the robot or wait for mapping to update.")
        return

    saved = costmapper.save_latest_costmap(path)
    print(f"save_map success={saved} path={path}")


def _handle_localization_command(localization: LocalizationModule | None) -> None:
    if localization is None:
        print("localization unavailable: module not enabled")
        return

    print(f"localization state={localization.get_state()}")
    print(f"localization match_score={localization.get_match_score():.3f}")


def _handle_hp_command(parts: list[str], latest_hp: list[float | None]) -> None:
    if len(parts) != 1:
        print("usage: hp")
        return

    hp = latest_hp[0]
    if hp is None:
        print("hp unavailable: no UART HP value received yet")
        return

    print(f"hp={hp:.1f}")


def _handle_restart_command(
    parts: list[str],
    connection: GO2Connection,
    latest_hp: list[float | None],
    dead_latched: list[bool],
    zero_blocked_until_positive: list[bool],
    hp_monitor: tuple[threading.Event, threading.Thread, list[float | None]] | None,
) -> None:
    if len(parts) != 1:
        print("usage: restart")
        return

    result = _execute_restart_action(
        connection,
        latest_hp,
        dead_latched,
        zero_blocked_until_positive,
        hp_monitor,
    )
    print(f"restart {result}")


def _mqtt_listener(
    broker_host: str,
    broker_port: int,
    robot_id: str,
    navigator: ReplanningAStarPlanner,
    explorer: WavefrontFrontierExplorer,
    connection: GO2Connection,
    costmapper: CostMapper | None,
    localization: LocalizationModule | None,
    dead_latched: list[bool],
    zero_blocked_until_positive: list[bool],
    latest_hp: list[float | None],
    hp_monitor: tuple[threading.Event, threading.Thread, list[float | None]] | None,
) -> None:
    """Background thread to listen for MQTT commands"""
    def on_connect(client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any) -> None:
        if reason_code == 0:
            topic_move = f"bb/v1/robot/{robot_id}/cmd/move"
            topic_stop = f"bb/v1/robot/{robot_id}/cmd/stop"
            topic_console = f"bb/v1/robot/{robot_id}/cmd/console"
            client.subscribe(topic_move)
            client.subscribe(topic_stop)
            client.subscribe(topic_console)
            print(f"[MQTT] Connected and subscribed to {topic_move}, {topic_stop}, {topic_console}")
        else:
            print(f"[MQTT] Connection failed: {reason_code}")

    def on_message(client: Any, userdata: Any, msg: Any) -> None:
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            print(f"[MQTT] Received: {msg.topic} -> {payload}")

            if "cmd/move" in msg.topic:
                params = payload.get("params", payload)
                x = float(params["x"])
                y = float(params["y"])
                yaw_deg = float(params.get("yaw", 0.0))

                goal = _pose_from_xy_yaw(x, y, yaw_deg)
                accepted = navigator.set_goal(goal)
                print(f"[MQTT] Goal set: ({x:.3f}, {y:.3f}, yaw={yaw_deg:.1f}deg) accepted={accepted}")

            elif "cmd/stop" in msg.topic:
                cancelled = navigator.cancel_goal()
                print(f"[MQTT] Goal cancelled: {cancelled}")

            elif "cmd/console" in msg.topic:
                raw_command = str(payload.get("command", "")).strip()
                if not raw_command:
                    print("[MQTT] Ignoring empty console command")
                    return

                parts = raw_command.split()
                if parts[0].lower() in {"quit", "exit"}:
                    print(f"[MQTT] Ignoring unsupported remote console command: {raw_command}")
                    return

                keep_running = _dispatch_command(
                    parts,
                    navigator,
                    explorer,
                    connection,
                    costmapper,
                    localization,
                    dead_latched,
                    zero_blocked_until_positive,
                    latest_hp,
                    hp_monitor,
                )
                print(f"[MQTT] Console command executed: {raw_command} keep_running={keep_running}")

        except Exception as e:
            print(f"[MQTT] Error processing message: {e}")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"go2_nav_{robot_id}")
    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(broker_host, broker_port, 60)
        print(f"[MQTT] Connecting to {broker_host}:{broker_port}...")
        client.loop_forever()
    except Exception as e:
        print(f"[MQTT] Connection error: {e}")


def _dispatch_command(
    parts: list[str],
    navigator: ReplanningAStarPlanner,
    explorer: WavefrontFrontierExplorer,
    connection: GO2Connection,
    costmapper: CostMapper | None,
    localization: LocalizationModule | None,
    dead_latched: list[bool],
    zero_blocked_until_positive: list[bool],
    latest_hp: list[float | None],
    hp_monitor: tuple[threading.Event, threading.Thread, list[float | None]] | None,
) -> bool:
    cmd = parts[0].lower()
    if cmd in {"quit", "exit"}:
        return False

    if cmd == "help":
        _print_help()
        return True

    if dead_latched[0]:
        if cmd in {"state", "localization", "hp", "restart"}:
            pass
        else:
            print("robot is dead; commands are locked")
            return True

    if cmd == "goal":
        _handle_goal_command(parts, navigator)
        return True

    if cmd == "explore":
        _handle_explore_command(parts, explorer)
        return True

    if cmd == "dead":
        _handle_dead_command(parts, navigator, explorer, connection)
        return True

    if cmd in {"recovery", "standup", "liedown", "damp"}:
        _handle_robot_command(parts, connection)
        return True

    if cmd == "save_map":
        _handle_save_map_command(parts, costmapper)
        return True

    if cmd == "hp":
        _handle_hp_command(parts, latest_hp)
        return True

    if cmd == "restart":
        _handle_restart_command(
            parts,
            connection,
            latest_hp,
            dead_latched,
            zero_blocked_until_positive,
            hp_monitor,
        )
        return True

    if cmd == "localization":
        _handle_localization_command(localization)
        return True

    if cmd == "state":
        print(f"planner state={navigator.get_state()}")
        print(f"goal reached={navigator.is_goal_reached()}")
        return True

    if cmd == "cancel":
        print(f"cancelled={navigator.cancel_goal()}")
        return True

    print(f"unknown command: {cmd}")
    _print_help()
    return True


def main() -> None:
    args = _build_parser().parse_args()

    voxel_device = _resolve_voxel_device(args.voxel_device)

    # Build module list
    modules = [
        go2_connection(),
        voxel_mapper(
            voxel_size=args.navigation_voxel_size,
            device=voxel_device,
            publish_interval=args.map_publish_interval,
        ),
        cost_mapper(
            algo="general",
            config=GeneralOccupancyConfig(use_float64=False),
            update_interval=args.costmap_update_interval,
        ),
    ]

    # Add localization if enabled
    if args.enable_localization or args.map_path:
        modules.append(localization_module())

    modules.extend([
        replanning_a_star_planner(),
        wavefront_frontier_explorer(goal_timeout=args.goal_timeout),
        websocket_vis(),
    ])

    # Same stack as `dimos run unitree-go2`, but headless (no UI module).
    blueprint = autoconnect(*modules).transports(JETSON_TRANSPORTS)

    if args.enable_localization or args.map_path:
        blueprint = blueprint.remappings(
            [
                (ReplanningAStarPlanner, "odom", "corrected_pose"),
                (WavefrontFrontierExplorer, "odom", "corrected_pose"),
                (WebsocketVisModule, "odom", "corrected_pose"),
            ]
        )

    blueprint = blueprint.global_config(
        robot_ip=args.robot_ip,
        unitree_connection=args.unitree_connection,
        viewer=args.viewer,
        n_workers=args.n_workers,
        memory_limit=args.memory_limit,
        planner_robot_speed=args.planner_robot_speed,
        robot_model="unitree_go2",
        simulation=True,
        mujoco_steps_per_frame=4,
        mujoco_start_pos=f"{args.initial_pose_x}, {args.initial_pose_y}",
        mujoco_start_yaw=args.initial_pose_yaw,
        mujoco_spawn_x=args.mujoco_spawn_x,
        mujoco_spawn_y=args.mujoco_spawn_y,
        mujoco_spawn_yaw=args.mujoco_spawn_yaw,
        map_path=args.map_path,
        mujoco_global_costmap_from_occupancy=(
            args.map_path if args.use_saved_map_as_global_costmap else None
        ),
        enable_localization=args.enable_localization,
        initial_pose_x=args.initial_pose_x,
        initial_pose_y=args.initial_pose_y,
        initial_pose_yaw=args.initial_pose_yaw,
    )

    pubsub.lcm.autoconf()  # type: ignore[attr-defined]
    coordinator = blueprint.build()

    navigator = coordinator.get_instance(ReplanningAStarPlanner)
    explorer = coordinator.get_instance(WavefrontFrontierExplorer)
    connection = coordinator.get_instance(GO2Connection)
    costmapper = coordinator.get_instance(CostMapper)
    localization = coordinator.get_instance(LocalizationModule)

    assert navigator is not None
    assert explorer is not None
    assert connection is not None

    print("Headless Go2 navigation is running.")
    print(
        f"robot_ip={args.robot_ip}, viewer={args.viewer}, "
        f"voxel_size={args.navigation_voxel_size}, voxel_device={voxel_device}"
    )
    print("battlebang UART dead-only bridge enabled (HP zero => abort + damp)")
    dead_latched = [False]
    zero_blocked_until_positive = [False]
    hp_monitor = _start_hp_monitor(
        navigator,
        explorer,
        connection,
        dead_latched,
        zero_blocked_until_positive,
    )
    latest_hp = hp_monitor[2] if hp_monitor is not None else [None]
    if args.map_path:
        print(f"map_path={args.map_path}")
        print("saved occupancy map reference enabled for localization")
    if args.use_saved_map_as_global_costmap and args.map_path:
        print("saved occupancy map preload enabled for planner/web global_costmap")
    if localization is not None:
        print("localization module enabled")

    # Start MQTT listener if broker is specified
    mqtt_thread = None
    if args.mqtt_broker:
        if not MQTT_AVAILABLE:
            print("[ERROR] MQTT requested but paho-mqtt is not installed.")
            print("Install with: uv pip install paho-mqtt")
            coordinator.stop()
            return

        print(f"[MQTT] Starting MQTT listener for robot_id={args.robot_id}")
        mqtt_thread = threading.Thread(
            target=_mqtt_listener,
            args=(
                args.mqtt_broker,
                args.mqtt_port,
                args.robot_id,
                navigator,
                explorer,
                connection,
                costmapper,
                localization,
                dead_latched,
                zero_blocked_until_positive,
                latest_hp,
                hp_monitor,
            ),
            daemon=True,
            name="MQTTListener"
        )
        mqtt_thread.start()
        print("[MQTT] MQTT listener started. Commands will be received from MQTT broker.")

    # Run recovery stand to unlock robot after standup
    if not args.skip_recovery:
        print("\n[INFO] Running recovery stand to unlock robot after standup...")
        try:
            time.sleep(2.0)  # Wait for standup to complete
            result = connection.publish_request(
                RTC_TOPIC["SPORT_MOD"],
                {"api_id": 1006}  # RecoveryStand
            )
            print(f"[INFO] Recovery stand result: {result}")
            time.sleep(1.0)
        except Exception as e:
            print(f"[WARN] Failed to run recovery stand: {e}")
            print("[WARN] You may need to manually unlock the robot with the controller")

    _print_help()

    if args.auto_explore:
        print(f"auto explore started={explorer.explore()}")

    try:
        while True:
            raw = input("go2-nav> ").strip()
            if not raw:
                continue

            parts = raw.split()
            if not _dispatch_command(
                parts,
                navigator,
                explorer,
                connection,
                costmapper,
                localization,
                dead_latched,
                zero_blocked_until_positive,
                latest_hp,
                hp_monitor,
            ):
                break

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if hp_monitor is not None:
            stop_event, thread, _ = hp_monitor
            stop_event.set()
            thread.join(timeout=1.0)
        try:
            explorer.stop_exploration()
        except Exception:
            pass
        coordinator.stop()


if __name__ == "__main__":
    main()
