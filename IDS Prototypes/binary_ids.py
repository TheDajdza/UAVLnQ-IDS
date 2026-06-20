import time
import threading
import numpy as np
import pandas as pd
import joblib
from pymavlink import mavutil
from scapy.all import sniff

# --- CONFIGURATION LAYER ---
CONNECTION_STRING = 'udp:127.0.0.1:14561'
NETWORK_INTERFACE = 'lo'

SCALER_PATH = 'binary_scaler.pkl'
MODEL_PATH = 'binary_gate_model.pkl'
COLUMNS_PATH = 'binary_columns.pkl'

# --- STEP 1: LOAD BINARY ARTIFACTS ---
print("🤖 Loading fresh binary security layers...")
try:
    static_scaler = joblib.load(SCALER_PATH)
    binary_model = joblib.load(MODEL_PATH)
    training_columns = joblib.load(COLUMNS_PATH)
    print(f"✅ Secure Pass-Through Active! Target Features Aligned: {len(training_columns)}")
except FileNotFoundError as e:
    print(f"❌ Error loading assets: {e}\nDid you run train_binary_glob.py?")
    exit(1)

# --- BACKGROUND ASYNCHRONOUS PACKET SNIFFER ---
total_packets_captured = 0
total_bytes_captured = 0
network_lock = threading.Lock()

def packet_callback(packet):
    global total_packets_captured, total_bytes_captured
    with network_lock:
        total_packets_captured += 1
        total_bytes_captured += len(packet)

def run_sniffer():
    port = CONNECTION_STRING.split(':')[-1]
    filter_str = f"udp port {port}"
    print(f"🎛️ Scapy BPF Filter applied: '{filter_str}'")
    sniff(iface=NETWORK_INTERFACE, filter=filter_str, prn=packet_callback, store=0)

sniffer_thread = threading.Thread(target=run_sniffer, daemon=True)
sniffer_thread.start()

# --- INITIALIZE VEHICLE STREAM CONNECTION ---
print(f"📡 Connecting to live stream on {CONNECTION_STRING}...")
vehicle = mavutil.mavlink_connection(CONNECTION_STRING)
vehicle.wait_heartbeat()
print("🛰️ Connected to Autopilot!")

# Exact columns dropped during master aggregation training
COLS_TO_DROP = ['attackType', 'target', 'timestamp', 'battery_level', 'battery_voltage', 
                'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type', 'alt']

def engineer_features_realtime(df_history):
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
    
    # Network metrics 
    df['packet_density_log'] = np.log1p(df['packet_count'])
    df['packet_variance_3s'] = df['packet_count'].rolling(window=3, min_periods=1).var().fillna(0)
    
    df['byte_density_log'] = np.log1p(df['byte_count'])
    df['byte_velocity'] = df['byte_count'].diff().fillna(0)
    
    # Drop metadata columns
    df_cleaned = df.drop(columns=[col for col in COLS_TO_DROP if col in df.columns], errors='ignore')
    X_numeric = df_cleaned.select_dtypes(include=[np.number])
    
    # Generate structural historical lookbacks (t-1 and t-2 offsets)
    X_t_minus_1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
    X_t_minus_2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')
    
    X_sequential = pd.concat([X_numeric, X_t_minus_1, X_t_minus_2], axis=1)
    
    return X_sequential.iloc[-1:]

# --- PHASE 2: RUNTIME MONITORING MATRIX ENGINE ---
print("🚀 Launching verified real-time binary monitoring engine... Standing guard.")

# Seed baseline tracking schema matching the layout of your dataset logs precisely
state = {
    "alt": 0.0, "velocity_x": 0.0, "velocity_y": 0.0, "velocity_z": 0.0,
    "ground_speed": 0.0, "air_speed": 0.0, "heading": 0.0,
    "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "battery_current": 0.0,
    "satellites_visible": 0, "packet_count": 0.0, "byte_count": 0.0,
    "lat": 0.0, "lon": 0.0, "battery_voltage": 0.0, "battery_level": 0,
    "mode": "UNKNOWN", "armed": False, "system_status": 0, "fix_type": 0
}

history_df = pd.DataFrame()
next_sample_time = time.time() + 1.0
last_msg_time = time.time()

prev_total_packets = total_packets_captured
prev_total_bytes = total_bytes_captured

try:
    while True:
        msg = vehicle.recv_match(blocking=False)
        if msg:
            last_msg_time = time.time()
            m_type = msg.get_type()
            
            if m_type == 'GPS_RAW_INT':
                state["lat"] = msg.lat / 1e7; state["lon"] = msg.lon / 1e7
                state["alt"] = msg.alt / 1000.0
                state["satellites_visible"] = msg.satellites_visible; state["fix_type"] = msg.fix_type
            elif m_type == 'VFR_HUD':
                state["ground_speed"] = msg.groundspeed; state["air_speed"] = msg.airspeed
                state["heading"] = msg.heading
            elif m_type == 'LOCAL_POSITION_NED':
                state["velocity_x"] = msg.vx / 100.0; state["velocity_y"] = msg.vy / 100.0; state["velocity_z"] = msg.vz / 100.0
            elif m_type == 'ATTITUDE':
                state["roll"] = msg.roll; state["pitch"] = msg.pitch; state["yaw"] = msg.yaw
            elif m_type == 'SYS_STATUS':
                state["battery_voltage"] = msg.voltage_battery / 1000.0
                state["battery_current"] = msg.current_battery / 100.0
                state["battery_level"] = msg.battery_remaining
            elif m_type == 'HEARTBEAT':
                state["mode"] = mavutil.mode_string_v10(msg)
                state["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                state["system_status"] = msg.system_status
        else:
            time.sleep(0.001)

        current_time = time.time()
        if current_time >= next_sample_time:
            with network_lock:
                snap_total_packets = total_packets_captured
                snap_total_bytes = total_bytes_captured
                
            pkt_count = snap_total_packets - prev_total_packets
            byt_count = snap_total_bytes - prev_total_bytes
            
            prev_total_packets = snap_total_packets
            prev_total_bytes = snap_total_bytes
                
            if current_time - last_msg_time > 2.0 or pkt_count < 2:
                print(f"⏱️ [{time.strftime('%H:%M:%S')}] Status: 🛑 SIMULATION DISCONNECTED / IDLE")
                next_sample_time += 1.0
                continue

            current_snapshot = state.copy()
            current_snapshot["timestamp"] = current_time
            current_snapshot["packet_count"] = float(pkt_count)
            current_snapshot["byte_count"] = float(byt_count)
            
            snap_df = pd.DataFrame([current_snapshot])
            history_df = pd.concat([history_df, snap_df], ignore_index=True)
            
            if len(history_df) > 10:
                history_df = history_df.iloc[-10:].reset_index(drop=True)
                
            if len(history_df) >= 3:
                # 1. Extract raw sequential row features
                fused_matrix_row = engineer_features_realtime(history_df)
                
                # 🔥 THE CRITICAL FIX: Explicitly force the runtime column positions
                # to match the exact matrix array order used during training.
                fused_matrix_row = fused_matrix_row.reindex(columns=training_columns, fill_value=0)
                
                # 2. Scale using pristine model metrics
                # Temporary Diagnostic Print
                print("DEBUG LIVE COLUMNS:", list(fused_matrix_row.columns))
                print("DEBUG LIVE VALUES :", fused_matrix_row.values[0][:5]) # Prints first 5 values
                X_scaled = static_scaler.transform(fused_matrix_row)
                
                # 3. Model Inference
                is_attack = binary_model.predict(X_scaled)[0]
                timestamp_str = time.strftime('%H:%M:%S')
                
                if is_attack == 0:
                    print(f"⏱️ [{timestamp_str}] Status: ✔️ SECURE | Mode: {current_snapshot['mode']} | Pkts/s: {pkt_count}")
                else:
                    print(f"⏱️ [{timestamp_str}] 🚨 ATTACK DETECTED !!! Status: ⚠️ ANOMALY INJECTED | Pkts/s: {pkt_count}")
                    
            else:
                print(f"⏳ Synchronizing lookback matrices... ({len(history_df)}/3s)")
                
            next_sample_time += 1.0
            
        time.sleep(0.005)

except KeyboardInterrupt:
    print("\n🛑 Real-Time Binary IDS Engine cleanly exited.")
