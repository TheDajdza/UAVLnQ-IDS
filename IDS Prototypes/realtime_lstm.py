import os
import time
import threading
import numpy as np
import pandas as pd
import joblib
from pymavlink import mavutil
from scapy.all import sniff
from tensorflow.keras.models import load_model

# --- CONFIGURATION LAYER ---
CONNECTION_STRING = 'udp:127.0.0.1:14561'
NETWORK_INTERFACE = 'lo'

# Model Assets from your training phase
LSTM_MODEL_PATH = 'drone_lstm_autoencoder.h5' # Ensure you saved your model to this path
SCALER_PATH = 'global_scaler.pkl'            # Scaler fitted during training
THRESHOLD = 0.3781                             # The 95.5th percentile sweet-spot from tuning

TIME_STEPS = 25                                # Must match training sequence length

# --- STEP 1: MOUNT DEEP LEARNING MODEL & SCALER ---
print("🤖 Loading Deep Cyber-Physical LSTM Memory Core...")
try:
    # Set environment variable to suppress any duplicate protobuf warnings
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    
    model = load_model(LSTM_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ LSTM Engine and Scaler successfully mounted!")
except Exception as e:
    print(f"❌ Error loading Deep Learning assets: {e}")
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

# --- AUTOMATED LIVE SELF-CALIBRATION FUNCTION FOR LSTM ---
def run_live_calibration():
    print("\n⏳ [PHASE 1: FAST LIVE ENVIRONMENT CALIBRATION]")
    print("Accelerating telemetry sync rate to 10Hz for rapid profiling...")
    
    calibration_snapshots = []
    
    # TUNING: Increase sample frequency to 10Hz (0.1s ticks)
    # 30 samples at 10Hz takes exactly 3.0 seconds to execute!
    FAST_SAMPLE_COUNT = 30 
    TICK_INTERVAL = 0.1    
    
    next_tick = time.time() + TICK_INTERVAL
    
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
    
    for sample_idx in range(FAST_SAMPLE_COUNT):
        # Keep reading incoming MAVLink packets as fast as possible to update the state
        timeout_expiry = time.time() + TICK_INTERVAL
        while time.time() < timeout_expiry:
            msg = vehicle.recv_match(blocking=False)
            if msg:
                m_type = msg.get_type()
                if m_type == 'GPS_RAW_INT': 
                    local_state["lat"] = msg.lat / 1e7; local_state["lon"] = msg.lon / 1e7
                    local_state["alt"] = msg.alt / 1000.0
                elif m_type == 'VFR_HUD':
                    local_state["ground_speed"] = msg.groundspeed; local_state["air_speed"] = msg.airspeed
                    local_state["heading"] = msg.heading
                elif m_type == 'LOCAL_POSITION_NED':
                    local_state["velocity_x"] = msg.vx / 100.0; local_state["velocity_y"] = msg.vy / 100.0; local_state["velocity_z"] = msg.vz / 100.0
                elif m_type == 'ATTITUDE':
                    local_state["roll"] = msg.roll; local_state["pitch"] = msg.pitch; local_state["yaw"] = msg.yaw
            time.sleep(0.001) # Short sleep to prevent CPU core pinning
            
        # Tick boundaries met: Harvest network metrics
        with network_lock:
            pkts = live_network["packet_count"]
            bytes_num = live_network["byte_count"]
            live_network["packet_count"] = 0; live_network["byte_count"] = 0
            
        snap = local_state.copy()
        snap["timestamp"] = time.time()
        
        # Scale network counts to represent an estimated per-second density footprint
        snap["packet_count"] = float(pkts) * (1.0 / TICK_INTERVAL)
        snap["byte_count"] = float(bytes_num) * (1.0 / TICK_INTERVAL)
        
        calib_history_df = pd.concat([calib_history_df, pd.DataFrame([snap])], ignore_index=True)
        
        # Once we have enough basic history to calculate physical differentials (need >= 3 rows)
        if len(calib_history_df) >= 3:
            processed_frame = engineer_live_features(calib_history_df)
            processed_frame = processed_frame.reindex(columns=scaler.feature_names_in_, fill_value=0)
            calibration_snapshots.append(processed_frame.iloc[-1].values)
            
        print(f"    ⚙️ Fast Profiling State | Progress: [{sample_idx + 1}/{FAST_SAMPLE_COUNT}]", end="\r")

    # Re-calculate environment statistics 
    calibration_matrix = np.array(calibration_snapshots)
    live_means = np.mean(calibration_matrix, axis=0)
    live_stds = np.std(calibration_matrix, axis=0)
    live_stds[live_stds == 0] = 1e-5 
    
    # Commit variables directly to the global pipeline memory
    scaler.mean_ = live_means
    scaler.scale_ = live_stds
    print("\n📊 [FAST CALIBRATION COMPLETE] Runtime scaler locked in under 3 seconds!\n")

sniffer_thread = threading.Thread(target=run_sniffer, daemon=True)
sniffer_thread.start()

# --- INITIALIZE VEHICLE STREAM CONNECTION ---
print(f"📡 Connecting to live stream on {CONNECTION_STRING}...")
vehicle = mavutil.mavlink_connection(CONNECTION_STRING)
vehicle.wait_heartbeat()
print("🛰️ Connected to Autopilot!")

# --- FEATURE ENGINEERING LAYER (MATCHES TRAINING PATH) ---
def engineer_live_features(df_history):
    df = df_history.copy()
    
    # Kinematic Derivative engineering
    df['acceleration'] = df['ground_speed'].diff().fillna(0)
    df['jerk'] = df['acceleration'].diff().fillna(0)
    
    # Coordinate drift differentials
    df['lat_diff'] = df['lat'].diff().fillna(0)
    df['lon_diff'] = df['lon'].diff().fillna(0)
    
    # Categorical and state alignments
    # Map typical modes to standard integer indicators if string labels show up
    mode_mapping = {'GUIDED': 1, 'AUTO': 2, 'LOITER': 3, 'ALT_HOLD': 4, 'LAND': 5, 'RTL': 6, 'UNKNOWN': 0}
    df['mode'] = df['mode'].map(mode_mapping).fillna(0).astype(int)
    df['armed'] = df['armed'].astype(int)
    
    status_mapping = {'ACTIVE': 1, 'STANDBY': 2, 'CRITICAL': 3}
    df['system_status'] = df['system_status'].map(status_mapping).fillna(0).astype(int)
    
    # Drop timestamp and format columns to match expected scalar array dimensions
    features_to_drop = ['timestamp']
    cleaned_df = df.drop(columns=features_to_drop, errors='ignore')
    
    return cleaned_df

# --- RUNTIME MONITORING ENGAGEMENT ---
print(f"🚀 Launching real-time LSTM window evaluation... Standing guard (Window size: {TIME_STEPS}).")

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
next_sample_time = time.time() + 1.0
last_msg_time = time.time()


try:
    run_live_calibration()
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

        current_time = time.time()
        if current_time >= next_sample_time:
            with network_lock:
                pkt_count = live_network["packet_count"]
                byt_count = live_network["byte_count"]
                live_network["packet_count"] = 0
                live_network["byte_count"] = 0
                
            # Disconnection Safe Check
            if current_time - last_msg_time > 2.0 or pkt_count < 10:
                print(f"⏱️ [{time.strftime('%H:%M:%S')}] Status: 🛑 STREAM DISCONNECTED / GROUND IDLE")
                next_sample_time += 1.0
                continue

            current_snapshot = state.copy()
            current_snapshot["timestamp"] = current_time
            current_snapshot["packet_count"] = float(pkt_count)
            current_snapshot["byte_count"] = float(byt_count)
            
            snap_df = pd.DataFrame([current_snapshot])
            history_df = pd.concat([history_df, snap_df], ignore_index=True)
            
            # Keep history only slightly larger than TIME_STEPS to conserve memory overhead
            if len(history_df) > (TIME_STEPS + 5):
                history_df = history_df.iloc[-(TIME_STEPS + 5):].reset_index(drop=True)
                
            # Evaluate only when enough flight context has built up
            if len(history_df) >= TIME_STEPS:
                # Slice exactly the length of TIME_STEPS needed
                active_window = history_df.iloc[-TIME_STEPS:]
                
                # Preprocess and scale features
                processed_window = engineer_live_features(active_window)
                processed_window = processed_window.reindex(columns=scaler.feature_names_in_, fill_value=0)
                scaled_window = scaler.transform(processed_window)
                
                # Reshape into a 3D Tensor expected by LSTM: (1, Timesteps, Features)
                lstm_input_tensor = np.expand_dims(scaled_window, axis=0)
                
                # Execute reconstruction inference
                lstm_reconstruction = model.predict(lstm_input_tensor, verbose=0)
                
                # Compute MAE reconstruction error
                mae_loss = np.mean(np.abs(lstm_reconstruction - lstm_input_tensor))
                
                timestamp_str = time.strftime('%H:%M:%S')
                
                if mae_loss <= THRESHOLD:
                    print(f"⏱️ [{timestamp_str}] Status: ✔️ SECURE | Error: {mae_loss:.4f} | Mode: {current_snapshot['mode']}")
                else:
                    # HEURISTIC DRIFT & DISARM DETECTOR INTERFACE
                    if current_snapshot['armed'] is False and current_snapshot['mode'] in ['GUIDED', 'AUTO', 'LOITER']:
                        threat_context = "CRITICAL_FORCED_DISARM_ATTACK"
                    elif mae_loss > (THRESHOLD * 2.5):
                        threat_context = "HIGH_VOLUME_FLOOD_OR_TERMINATION"
                    else:
                        threat_context = "STEALTH_MANIPULATION_OR_SPOOFING"
                        
                    print(f"⏱️ [{timestamp_str}] 🚨 ANOMALY ALERT! | Error: {mae_loss:.4f} !!! -> Target Profile: [{threat_context}]")
                    
            else:
                print(f"⏳ Accumulating temporal lookback array matrix... ({len(history_df)}/{TIME_STEPS}s)")
                
            next_sample_time += 1.0
            
        time.sleep(0.005)

except KeyboardInterrupt:
    print("\n🛑 Deep-Telemetry Realtime IDS Engine stopped cleanly.")
