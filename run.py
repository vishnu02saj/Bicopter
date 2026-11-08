#!/usr/bin/env python3

import argparse
import csv
import json
import socket
import struct
import sys
import time
import random
from vehicle import BicopterSim


def parse_args():
    parser = argparse.ArgumentParser(
        description="ArduPilot SITL bridge for BicopterSim"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to aircraft YAML"
    )
    parser.add_argument(
        "--port", type=int, default=9002, help="UDP port for SITL"
    )
    parser.add_argument(
        "--output-log",
        type=str,
        default="sim_log.csv",
        help="Path to save CSV telemetry log on shutdown",
    )
    parser.add_argument(
        "--physics-log",
        type=str,
        default=None,
        help="Optional path for high-rate motor, force, and PyBullet telemetry",
    )
    parser.add_argument(
        "--gyro-noise",
        type=float,
        default=0.0,
        metavar="RAD_S",
        help="Uniform gyro-noise half-range in rad/s sent to ArduPilot (default: 0.0)",
    )
    return parser.parse_args()


def to_list(val):
    """Safely converts NumPy arrays, tuples, or scalar values into JSON-serializable Python structures."""
    if hasattr(val, "tolist"):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return list(val)
    return val


def main():
    args = parse_args()

    # ---------------------------------------------------------
    # Initialize simulator
    # ---------------------------------------------------------
    sim = BicopterSim(config_path=args.config, log_filename=args.physics_log)

    # ---------------------------------------------------------
    # UDP communication
    # ---------------------------------------------------------
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", args.port))
    sock.settimeout(0.1)

    print(f"Listening for SITL on UDP port {args.port}")

    # ---------------------------------------------------------
    # SITL packet state & Lockstep tracking
    # ---------------------------------------------------------
    last_SITL_frame = -1
    connected = False

    frame_count = 0
    frame_time = time.time()
    print_frame_count = 1000

    parse_format = "HHI16H"
    expected_size = struct.calcsize(parse_format)
    magic = 18458

    log_fields = [
        "sys_time", "sys_time_ns", "sim_time", "sitl_frame",
        "sitl_frame_rate_hz", "t", "x", "y", "z", "roll", "pitch",
        "yaw", "u", "v", "w", "p", "q", "r", "ax", "ay", "az",
        *[f"sitl_pwm_{index}" for index in range(16)],
        "motor_pwm_0", "motor_pwm_1", "omega_cmd_0", "omega_cmd_1",
        "omega_0", "omega_1", "slew_limited_0", "slew_limited_1",
    ]
    telemetry_file = open(args.output_log, "w", newline="")
    telemetry_writer = csv.DictWriter(telemetry_file, fieldnames=log_fields)
    telemetry_writer.writeheader()

    try:
        while True:
            try:
                data, address = sock.recvfrom(100)
            except socket.timeout:
                continue
            except OSError:
                time.sleep(0.01)
                continue

            # Validate packet size
            if len(data) != expected_size:
                print(f"Bad packet size: {len(data)}")
                continue

            # Decode SITL packet header
            decoded = struct.unpack(parse_format, data)
            if decoded[0] != magic:
                print(f"Incorrect magic: {decoded[0]}")
                continue

            frame_rate = decoded[1]
            frame_number = decoded[2]
            pwm = decoded[3:]
            #print('PWM:', pwm)

            # -----------------------------------------------------
            # Lockstep: advance physics only on new frames.  The simulator's
            # fixed physics_dt is retained; the frame interval is passed to
            # step() as its requested duration.
            # -----------------------------------------------------
            if frame_number != last_SITL_frame:
                elapsed_frames = 1
                if frame_number < last_SITL_frame:
                    sim.reset()
                    print(
                        f"Controller reset: {last_SITL_frame} -> {frame_number}"
                    )
                elif frame_number != last_SITL_frame + 1 and connected:
                    missed = frame_number - last_SITL_frame - 1
                    print(f"Missed {missed} frames")
                    # Keep simulation time synchronized even when UDP drops a
                    # packet.  The latest PWM is held over the missed interval.
                    elapsed_frames = missed + 1

                last_SITL_frame = frame_number

                # Capture wall-clock system time
                sys_time_ns = time.time_ns()
                sys_time = sys_time_ns * 1e-9

                # Apply controls and advance simulation time deterministically
                sim.pwm_to_controls(
                    pwm,
                    frame_number=frame_number,
                    frame_rate_hz=frame_rate,
                    wall_timestamp=sys_time,
                    wall_timestamp_ns=sys_time_ns,
                )
                frame_dt = (
                    elapsed_frames / float(frame_rate)
                    if frame_rate > 0 else None
                )
                phys_time, gyro, accel, pos, euler, velo, quaternion = sim.step(frame_dt)

                # Log state record with system time and sim time
                telemetry_writer.writerow(
                    {
                        "sys_time": sys_time,
                        "sys_time_ns": sys_time_ns,
                        "sim_time": phys_time,
                        "sitl_frame": frame_number,
                        "sitl_frame_rate_hz": frame_rate,
                        "t": phys_time,
                        "x": pos[0],
                        "y": pos[1],
                        "z": pos[2],
                        "roll": euler[0],
                        "pitch": euler[1],
                        "yaw": euler[2],
                        "u": velo[0],
                        "v": velo[1],
                        "w": velo[2],
                        "p": gyro[0],
                        "q": gyro[1],
                        "r": gyro[2],
                        "ax": accel[0],
                        "ay": accel[1],
                        "az": accel[2],
                        **{f"sitl_pwm_{index}": value for index, value in enumerate(pwm)},
                        "motor_pwm_0": sim.motor_pwm_list[0],
                        "motor_pwm_1": sim.motor_pwm_list[1],
                        "omega_cmd_0": sim.Omega_cmd_list[0],
                        "omega_cmd_1": sim.Omega_cmd_list[1],
                        "omega_0": sim.Omega_list[0],
                        "omega_1": sim.Omega_list[1],
                        "slew_limited_0": int(sim.motors[0].last_slew_limited),
                        "slew_limited_1": int(sim.motors[1].last_slew_limited),
                    }
                )

            if not connected:
                connected = True
                print(f"Connected to SITL at {address}")

            frame_count += 1

            # -----------------------------------------------------
            # Send sensor/state data back to ArduPilot
            # -----------------------------------------------------
            gyro = tuple(
                g + random.uniform(-args.gyro_noise, args.gyro_noise)
                for g in gyro
            )
            json_data = {
                "timestamp": float(phys_time),
                "imu": {
                    "gyro": to_list(gyro),
                    "accel_body": to_list(accel),
                },
                "position": to_list(pos),
                "attitude": to_list(euler),
                "velocity": to_list(velo),
                #"quaternion": to_list(quaternion),
            }

            sock.sendto(
                (json.dumps(json_data, separators=(",", ":")) + "\n").encode(
                    "ascii"
                ),
                address,
            )

            # Periodic performance diagnostic output
            if frame_count % print_frame_count == 0:
                now = time.time()
                total_time = now - frame_time
                print(
                    f"Packets: {print_frame_count / total_time:.2f} Hz | "
                    f"SimTime: {phys_time:.3f} | physics_dt: {sim.physics_dt:.6f}"
                )
                frame_time = now

    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")
    finally:
        telemetry_file.flush()
        telemetry_file.close()
        print(f"Telemetry log saved to {args.output_log}")
        sock.close()


if __name__ == "__main__":
    main()
