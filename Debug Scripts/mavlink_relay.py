#!/usr/bin/env python3

import pandas as pd
import time
import socket
from pymavlink import mavutil

CSV_FILE = "fused_drone_1_20260524_185841.csv"

UDP_TARGET = "127.0.0.1"
UDP_PORT = 14551

# MAVLink output
master = mavutil.mavlink_connection(
    f"udpout:{UDP_TARGET}:{UDP_PORT}",
    source_system=1
)

# Raw UDP socket for generating traffic visible to Scapy
udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print("Loading CSV...")
df = pd.read_csv(CSV_FILE)

print(f"Loaded {len(df)} samples")
print("Starting replay...")

boot_time = time.time()

for idx, row in df.iterrows():

    #
    # HEARTBEAT
    #
    base_mode = 0

    if str(row["armed"]).lower() == "true":
        base_mode |= mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED

    master.mav.heartbeat_send(
        mavutil.mavlink.MAV_TYPE_QUADROTOR,
        mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
        base_mode,
        0,
        mavutil.mavlink.MAV_STATE_ACTIVE
    )

    #
    # GPS_RAW_INT
    #
    master.mav.gps_raw_int_send(
        int(time.time() * 1e6),
        int(row["fix_type"]),
        int(row["lat"] * 1e7),
        int(row["lon"] * 1e7),
        int(row["alt"] * 1000),
        100,
        100,
	int(row["ground_speed"]*100),
	int(row["heading"]*100),
        int(row["satellites_visible"]),
    )

    #
    # VFR_HUD
    #
    master.mav.vfr_hud_send(
        float(row["air_speed"]),
        float(row["ground_speed"]),
        int(row["heading"]),
        0,
        float(row["alt"]),
        0
    )

    #
    # LOCAL_POSITION_NED
    #
    time_boot_ms = int((time.time() - boot_time)*1000)
    master.mav.local_position_ned_send(
        time_boot_ms,
        0,
        0,
        -float(row["alt"]),
        float(row["velocity_x"]) * 100,
        float(row["velocity_y"]) * 100,
        float(row["velocity_z"]) * 100
    )

    #
    # ATTITUDE
    #
    master.mav.attitude_send(
        time_boot_ms,
        float(row["roll"]),
        float(row["pitch"]),
        float(row["yaw"]),
        0,
        0,
        0
    )

    #
    # SYS_STATUS
    #
    master.mav.sys_status_send(
        0,
        0,
        0,
        int(row["battery_voltage"] * 1000),
        int(row["battery_current"] * 100),
        int(row["battery_level"]),
        0,
        0,
        0,
        0,
        0,
        0,
        0
    )

    #
    # Generate network traffic
    #
    pkt_count = int(float(row["packet_count"]))
    byte_count = int(float(row["byte_count"]))

    if pkt_count > 0:

        payload_size = max(1, byte_count // pkt_count)

        for _ in range(pkt_count):
            udp_sock.sendto(
                b'A' * payload_size,
                (UDP_TARGET, UDP_PORT)
            )

    print(
        f"[{idx+1}/{len(df)}] "
        f"mode={row['mode']} "
        f"attack={row['attackType']} "
        f"pkts={pkt_count}"
    )

    #
    # Replay rate
    #
    time.sleep(1)

print("Replay complete.")
