import time
from pymavlink import mavutil

# Connect to one of your SITL output ports (e.g., Drone 1 on 14551)
connection_string = 'udp:127.0.0.1:14551'
print(f"Connecting to telemetry stream on {connection_string}...")
vehicle = mavutil.mavlink_connection(connection_string)

# Wait for the first heartbeat to confirm connection
vehicle.wait_heartbeat()
print("Heartbeat received! Extracting real-time dataset...")

# Initialize a data store for our fields
telemetry = {
    "timestamp": 0.0, "lat": 0.0, "lon": 0.0, "alt": 0.0,
    "velocity_x": 0.0, "velocity_y": 0.0, "velocity_z": 0.0,
    "ground_speed": 0.0, "air_speed": 0.0, "heading": 0.0,
    "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
    "battery_voltage": 0.0, "battery_current": 0.0, "battery_level": 0,
    "mode": "UNKNOWN", "armed": False, "system_status": 0,
    "satellites_visible": 0, "fix_type": 0
}

# CSV Header print out
print(",".join(telemetry.keys()))

try:
    while True:
        # Grab any incoming MAVLink message
        msg = vehicle.recv_match(blocking=True)
        if not msg:
            continue
            
        msg_type = msg.get_type()
        telemetry["timestamp"] = time.time() # Real-world epoch time

        # 1. GPS Position & Health
        if msg_type == 'GPS_RAW_INT':
            telemetry["lat"] = msg.lat / 1e7
            telemetry["lon"] = msg.lon / 1e7
            telemetry["alt"] = msg.alt / 1000.0  # mm to meters
            telemetry["satellites_visible"] = msg.satellites_visible
            telemetry["fix_type"] = msg.fix_type

        # 2. Speeds & Heading
        elif msg_type == 'VFR_HUD':
            telemetry["ground_speed"] = msg.groundspeed
            telemetry["air_speed"] = msg.airspeed
            telemetry["heading"] = msg.heading

        # 3. Velocities (Local NED framework)
        elif msg_type == 'LOCAL_POSITION_NED':
            telemetry["velocity_x"] = msg.vx / 100.0 # cm/s to m/s depending on ArduPilot version
            telemetry["velocity_y"] = msg.vy / 100.0
            telemetry["velocity_z"] = msg.vz / 100.0

        # 4. Orientation (Attitude)
        elif msg_type == 'ATTITUDE':
            telemetry["roll"] = msg.roll    # Radians
            telemetry["pitch"] = msg.pitch  # Radians
            telemetry["yaw"] = msg.yaw      # Radians

	# 5. Power Metrics & System State
        elif msg_type == 'SYS_STATUS':
            telemetry["battery_voltage"] = msg.voltage_battery / 1000.0 # mV to V
            telemetry["battery_current"] = msg.current_battery / 100.0   # 10mA to Amps
            telemetry["battery_level"] = msg.battery_remaining
            # REMOVED the system_status line from here to prevent the crash

        # 6. Flight Mode & Armed Status
        elif msg_type == 'HEARTBEAT':
            telemetry["mode"] = mavutil.mode_string_v10(msg)
            telemetry["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            # ADDED HERE: Extract system_status from the heartbeat packet where it belongs
            telemetry["system_status"] = msg.system_status

        # Print the data row in real-time comma-separated format
        row_values = [str(telemetry[key]) for key in telemetry.keys()]
        print(",".join(row_values), flush=True)

except KeyboardInterrupt:
    print("\nStopping real-time data extraction.")
