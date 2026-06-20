import time
import threading
import numpy as np
import pandas as pd
from pymavlink import mavutil
from scapy.all import sniff

# --- CONFIGURATION LAYER ---
CONNECTION_STRING = 'udp:127.0.0.1:14551'
NETWORK_INTERFACE = 'lo'  # Loopback interface for local SITL simulations

# --- BACKGROUND ASYNCHRONOUS SNIFFER ---
live_network = {"packet_count": 0, "byte_count": 0}
network_lock = threading.Lock()

def packet_callback(packet):
    global live_network
    with network_lock:
        live_network["packet_count"] += 1
        live_network["byte_count"] += len(packet)

def run_sniffer():
    sniff(iface=NETWORK_INTERFACE, prn=packet_callback, store=0)

# Start network sniffer thread as a daemon
sniffer_thread = threading.Thread(target=run_sniffer, daemon=True)
sniffer_thread.start()

# --- INITIALIZE VEHICLE CONNECTION ---
print(f"📡 Connecting to live stream on {CONNECTION_STRING}...")
vehicle = mavutil.mavlink_connection(CONNECTION_STRING)
vehicle.wait_heartbeat()
print("✅ Heartbeat received! Initializing Telemetry+Network Window Buffer Layers...\n")

# State store - completely stripped of motor1-motor4 tracking variables
state = {
    "lat": 0.0, "lon": 0.0, "alt": 0.0,
    "velocity_x": 0.0, "velocity_y": 0.0, "velocity_z": 0.0,
    "ground_speed": 0.0, "air_speed": 0.0, "heading": 0.0,
    "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
    "battery_voltage": 0.0, "battery_current": 0.0, "battery_level": 0,
    "mode": "UNKNOWN", "armed": False, "system_status": 0,
    "satellites_visible": 0, "fix_type": 0
}

history_df = pd.DataFrame()

# Strict drop feature tracking array mapping exactly to our drop protocol
COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type']

def engineer_and_format_row(df_history):
    """Processes historical snapshots without actuator dimensions down to model structure."""
    df = df_history.copy()
    
    # Kinematics calculations 
    vx = df['velocity_x']
    vy = df['velocity_y']
    vz = df['velocity_z']
    df['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
    df['kinematic_acceleration'] = df['kinematic_velocity'].diff().fillna(0)
    df['z_axis_jerk'] = df['velocity_z'].diff().fillna(0)
    
    df['altitude_delta'] = df['alt'].diff().fillna(0)
    df['heading_delta'] = df['heading'].diff().fillna(0)
    df['heading_delta'] = (df['heading_delta'] + 180) % 360 - 180
    df['speed_divergence'] = (df['ground_speed'] - df['air_speed']).abs()
    
    # Network metric smoothing 
    df['packet_density_log'] = np.log1p(df['packet_count'])
    df['packet_variance_3s'] = df['packet_count'].rolling(window=3, min_periods=1).var().fillna(0)
    
    df['byte_density_log'] = np.log1p(df['byte_count'])
    df['byte_velocity'] = df['byte_count'].diff().fillna(0)
    
    # Drop identifying categoricals to align feature spaces
    df_cleaned = df.drop(columns=[col for col in COLS_TO_DROP if col in df.columns], errors='ignore')
    
    # Isolate remaining numerical features (t)
    X_numeric = df_cleaned.select_dtypes(include=[np.number])
    
    # Generate temporal context layout variables (t-1 and t-2)
    X_t_minus_1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
    X_t_minus_2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')
    
    X_sequential = pd.concat([X_numeric, X_t_minus_1, X_t_minus_2], axis=1)
    
    return X_sequential.iloc[-1:]

# --- LIVE TIMED RUNTIME LOOP ---
next_sample_time = time.time() + 1.0

try:
    while True:
        # Step A: Accumulate incoming MAVLink frames (Ignoring SERVO_OUTPUT_RAW commands completely)
        msg = vehicle.recv_match(blocking=False)
        if msg:
            m_type = msg.get_type()
            
            if m_type == 'GPS_RAW_INT':
                state["lat"] = msg.lat / 1e7
                state["lon"] = msg.lon / 1e7
                state["alt"] = msg.alt / 1000.0
                state["satellites_visible"] = msg.satellites_visible
                state["fix_type"] = msg.fix_type
            elif m_type == 'VFR_HUD':
                state["ground_speed"] = msg.groundspeed
                state["air_speed"] = msg.airspeed
                state["heading"] = msg.heading
            elif m_type == 'LOCAL_POSITION_NED':
                state["velocity_x"] = msg.vx / 100.0
                state["velocity_y"] = msg.vy / 100.0
                state["velocity_z"] = msg.vz / 100.0
            elif m_type == 'ATTITUDE':
                state["roll"] = msg.roll
                state["pitch"] = msg.pitch
                state["yaw"] = msg.yaw
            elif m_type == 'SYS_STATUS':
                state["battery_voltage"] = msg.voltage_battery / 1000.0
                state["battery_current"] = msg.current_battery / 100.0
                state["battery_level"] = msg.battery_remaining
            elif m_type == 'HEARTBEAT':
                state["mode"] = mavutil.mode_string_v10(msg)
                state["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                state["system_status"] = msg.system_status

        # Step B: 1-Second Sampling Window Execution
        current_time = time.time()
        if current_time >= next_sample_time:
            with network_lock:
                pkt_count = live_network["packet_count"]
                byt_count = live_network["byte_count"]
                live_network["packet_count"] = 0
                live_network["byte_count"] = 0
                
            current_snapshot = state.copy()
            current_snapshot["timestamp"] = current_time
            current_snapshot["packet_count"] = float(pkt_count)
            current_snapshot["byte_count"] = float(byt_count)
            
            snap_df = pd.DataFrame([current_snapshot])
            history_df = pd.concat([history_df, snap_df], ignore_index=True)
            
            if len(history_df) > 10:
                history_df = history_df.iloc[-10:].reset_index(drop=True)
                
            if len(history_df) >= 3:
                fused_matrix_row = engineer_and_format_row(history_df)
                
                print(f"⏱️ Matrix Compiled at {time.strftime('%H:%M:%S')} | "
                      f"New Shape: {fused_matrix_row.shape} | "
                      f"Packets: {pkt_count} | "
                      f"Live Alt: {current_snapshot['alt']:.2f}m")
            else:
                print(f"⏳ Accumulating window dependency... ({len(history_df)}/3 seconds)")
                
            next_sample_time += 1.0
            
        time.sleep(0.005)

except KeyboardInterrupt:
    print("\n🛑 Real-time feature matrix compilation terminated.")
