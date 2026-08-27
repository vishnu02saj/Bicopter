#!/usr/bin/env python3
import time
import math
import socket
import struct
import json
import argparse

from vehicle import BicopterSim   # keep this file with your aero + pybullet logic

GRAVITY_MSS = 9.80665


def parse_args():
    parser = argparse.ArgumentParser(description="ArduPilot SITL bridge for BicopterSim")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    parser.add_argument("--port", type=int, default=9002, help="UDP port for SITL")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Init simulation (BicopterSim from sim_vehicle.py) ---
    sim = BicopterSim(config_path=args.config)

    # --- UDP communication setup (pattern from robot.py) [1] ---
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('', args.port))
    sock.settimeout(0.1)
    print(f"Listening for SITL on UDP port {args.port}")

    last_SITL_frame = -1
    connected = False
    frame_count = 0
    frame_time = time.time()
    print_frame_count = 1000


    parse_format = 'HHI16H'
    magic = 18458

    # --- Main loop (mirrors robot.py) [1] ---
    while True:
        try:
            data, address = sock.recvfrom(100)
        except Exception:
            time.sleep(0.01)
            continue

        if len(data) != struct.calcsize(parse_format):
            print(f"Bad packet size: {len(data)}")
            continue

        decoded = struct.unpack(parse_format, data)
        if decoded[0] != magic:
            print(f"Incorrect magic: {decoded[0]}")
            continue

        frame_number = decoded[2]
        pwm = decoded[3:]  # 16-channel PWM array

        # Frame continuity / reset logic [1]
        if frame_number < last_SITL_frame:
            sim.reset()
            print("Controller reset")
        elif frame_number != last_SITL_frame + 1 and connected:
            print(f"Missed {frame_number - last_SITL_frame - 1} frames")

        last_SITL_frame = frame_number

        if not connected:
            connected = True
            print(f"Connected to {address}")

        frame_count += 1

        # --- physics_step: PWM -> controls -> step sim ---
        print(f"PWM: {pwm}")  # optional debug print
        sim.pwm_to_controls(pwm)  # map PWM to rotors / control surfaces
        phys_time, gyro, accel, pos, euler, velo = sim.step()

        # Build JSON payload (same pattern as robot.py) [1]
        json_data = {
            "timestamp": phys_time,
            "imu": {
                "gyro": gyro,
                "accel_body": accel
            },
            "position": pos,
            "attitude": euler,
            "velocity": velo
        }

        sock.sendto(
            (json.dumps(json_data, separators=(',', ':')) + "\n").encode("ascii"),
            address
        )

        # Optional performance print
        if frame_count % print_frame_count == 0:
            now = time.time()
            total_time = now - frame_time
            #print(f"{print_frame_count / total_time:.2f} fps "
            #      f"T={phys_time:.3f} dt={total_time:.3f}")
            frame_time = now

        import pandas as pd

        logs = []

        ...
        # inside main loop, after sim.step(...)
        phys_time, gyro, accel, pos, euler, velo = sim.step()

        logs.append({
            "t": phys_time,
            "x": pos[0], "y": pos[1], "z": pos[2],
            "roll": euler[0], "pitch": euler[1], "yaw": euler[2],
            "u": velo[0], "v": velo[1], "w": velo[2],
            "p": gyro[0], "q": gyro[1], "r": gyro[2],
            "ax": accel[0], "ay": accel[1], "az": accel[2],
        })

        ...
        # after the loop or on some termination condition:
        pd.DataFrame(logs).to_csv("sitl_log.csv", index=False)    


if __name__ == "__main__":
    main()