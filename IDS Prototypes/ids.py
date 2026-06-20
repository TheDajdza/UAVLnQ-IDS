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

SCALER_PATH = 'global_scaler.pkl'
GATE_MODEL_PATH = 'fed_gate_model.pkl'
SORTER_MODEL_PATH = 'fed_sorter_model.pkl'
ENCODER_PATH = 'global_encoder.pkl'
COLUMNS_PATH = 'feature_columns.pkl'

# --- STEP 1: LOAD FEDERATED ARTIFACTS ---
print("🤖 Loading federated cyber-physical defense weights...")
try:
    global_scaler = joblib.load(SCALER_PATH)
    fed_gate_model = joblib.load(GATE_MODEL_PATH)
    fed_sorter_model = joblib.load(SORTER_MODEL_PATH)
    global_encoder = joblib.load(ENCODER_PATH)
    training_columns = joblib.load(COLUMNS_PATH)
    print("✅ Model layers and feature columns successfully mounted!")
except FileNotFoundError as e:
    print(f"❌ Error loading serialization assets: {e}")
    exit(1)

# --- BACKGROUND ASYNCHRONOUS PACKET SNIFFER ---
live_network = {"packet_count": 0, "byte_count": 0}
network_lock = threading.Lock()

def packet_callback(packet):
    global live_network
    with network_lock:
        live_network["packet_count"] += 1
        live_network["byte_count"] += len(packet)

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

COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type']

def engineer_and_format_row(df_history):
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
    
    df_cleaned = df.drop(columns=[col for col in COLS_TO_DROP if col in df.columns], errors='ignore')
    X_numeric = df_cleaned.select_dtypes(include=[np.number])
    
    X_t_minus_1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
    X_t_minus_2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')
    
    X_sequential = pd.concat([X_numeric, X_t_minus_1, X_t_minus_2], axis=1)
    
    return X_sequential.iloc[-1:]

# --- AUTOMATED LIVE SELF-CALIBRATION FUNCTION ---
def run_live_calibration():
    print("\n⏳ [PHASE 1: LIVE ENVIRONMENT CALIBRATION]")
    print("Analyzing baseline network and kinematic environmental fluctuations...")
    
    calibration_snapshots = []
    sample_countdown = 10
    next_tick = time.time() + 0.5
    
    local_state = {
        "lat": 0.0, "lon": 0.0, "alt": 0.0,
        "velocity_x": 0.0, "velocity_y": 0.0, "velocity_z": 0.0,
        "ground_speed": 0.0, "air_speed": 0.0, "heading": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
        "battery_voltage": 0.0, "battery_current": 0.0, "battery_level": 0,
        "mode": "UNKNOWN", "armed": False, "system_status": 0,
        "satellites_visible": 0, "fix_type": 0
    }
    
    calib_history_df = pd.DataFrame()
    
    while sample_countdown > 0:
        msg = vehicle.recv_match(blocking=False)
        if msg:
            m_type = msg.get_type()
            if m_type == 'GPS_RAW_INT': local_state["alt"] = msg.alt / 1000.0
            elif m_type == 'VFR_HUD':
                local_state["ground_speed"] = msg.groundspeed
                local_state["air_speed"] = msg.airspeed
                local_state["heading"] = msg.heading
            elif m_type == 'LOCAL_POSITION_NED':
                local_state["velocity_x"] = msg.vx / 100.0
                local_state["velocity_y"] = msg.vy / 100.0
                local_state["velocity_z"] = msg.vz / 100.0
            elif m_type == 'ATTITUDE':
                local_state["roll"] = msg.roll; local_state["pitch"] = msg.pitch; local_state["yaw"] = msg.yaw

        now = time.time()
        if now >= next_tick:
            with network_lock:
                pkts = live_network["packet_count"]
                bytes_num = live_network["byte_count"]
                live_network["packet_count"] = 0
                live_network["byte_count"] = 0
                
            snap = local_state.copy()
            snap["timestamp"] = now
            snap["packet_count"] = float(pkts)
            snap["byte_count"] = float(bytes_num)
            
            calib_history_df = pd.concat([calib_history_df, pd.DataFrame([snap])], ignore_index=True)
            
            if len(calib_history_df) >= 3:
                matrix_row = engineer_and_format_row(calib_history_df)
                matrix_row = matrix_row.reindex(columns=training_columns, fill_value=0)
                calibration_snapshots.append(matrix_row.iloc[0].values)
                print(f"   ⚙️ Profiling Background State ({11 - sample_countdown}/10s) | Packets/s: {pkts}")
                sample_countdown -= 1
                
            next_tick += 0.5
        time.sleep(0.005)
        
    calibration_matrix = np.array(calibration_snapshots)
    live_means = np.mean(calibration_matrix, axis=0)
    live_stds = np.std(calibration_matrix, axis=0)
    live_stds[live_stds == 0] = 1e-5
    global_scaler.mean_ = 0.99 * global_scaler.mean_ + 0.01 * live_means
    global_scaler.scale_ = 0.99 * global_scaler.scale_ + 0.01 * live_stds
    print("📊 [CALIBRATION COMPLETE] Runtime environment normalized successfully!\n")

run_live_calibration()

# --- PHASE 2: RUNTIME MONITORING MATRIX ENGINE ---
print("🚀 Launching real-time intrusion monitoring... Standing guard.")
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
next_sample_time = time.time() + 0.5
last_msg_time = time.time()

try:
    while True:
        msg = vehicle.recv_match(blocking=False)
        if msg:
            last_msg_time = time.time()  # Reset watchdog timer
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

        current_time = time.time()
        if current_time >= next_sample_time:
            with network_lock:
                pkt_count = live_network["packet_count"]
                byt_count = live_network["byte_count"]
                live_network["packet_count"] = 0
                live_network["byte_count"] = 0
                
            # SAFETY FILTER: If the simulation closed (no packets or missing telemetry), stop evaluating to avoid false flags
            if current_time - last_msg_time > 2.0 or pkt_count < 10:
                print(f"⏱️ [{time.strftime('%H:%M:%S')}] Status: 🛑 SIMULATION DISCONNECTED / IDLE")
                next_sample_time += 0.5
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
                fused_matrix_row = engineer_and_format_row(history_df)
                fused_matrix_row = fused_matrix_row.reindex(columns=training_columns, fill_value=0)
                
                X_scaled = global_scaler.transform(fused_matrix_row)
                is_anomaly = fed_gate_model.predict(X_scaled)[0]
                timestamp_str = time.strftime('%H:%M:%S')
                
                if is_anomaly == 0:
                    print(f"⏱️ [{timestamp_str}] Status: ✔️ SECURE | Mode: {current_snapshot['mode']} | Pkts/s: {pkt_count}")
                else:
                    # 🚀 FORCED DISARM ATTACK ANALYSIS 🚀
                    # If an anomaly is found and the drone's telemetry reports it is suddenly UNARMED 
                    # while its state machine says it should be flying in a dynamic guided/auto mission:
                    if current_snapshot['armed'] is False and current_snapshot['mode'] in ['GUIDED', 'AUTO', 'LOITER', 'ALT_HOLD']:
                        attack_name = "FORCED_DISARM_ATTACK"
                    else:
                        pred_idx = fed_sorter_model.predict(X_scaled)[0]
                        attack_name = global_encoder.classes_[pred_idx].upper()
                    
                    print(f"⏱️ [{timestamp_str}] 🚨 ATTACK DETECTED -> Classification: [{attack_name}] | Pkts/s: {pkt_count} !!!")
                    
            else:
                print(f"⏳ Synchronizing context lookback layers... ({len(history_df)}/3s)")
                
            next_sample_time += 0.5
            
        time.sleep(0.005)



except KeyboardInterrupt:
    history_df.to_csv("history_df.csv", index=False)
    print("\n🛑 Cyber-Physical IDS Engine stopped cleanly.")
