import os
import sys
import time
import socket
import pickle
import struct
import joblib
import threading
import numpy as np

# --- NETWORK CONFIGURATION (UPDATE PER DRONE) ---
MY_IP = "127.0.0.1"        
MY_PORT = 14661            # Change to: 14561 (Drone 1), 14571 (Drone 2), or 14581 (Drone 3)
MY_DRONE_NAME = "drone_2"  # Change to: 'drone_1', 'drone_2', or 'drone_3'

# Configure the OTHER two drones in your 3-drone setup
PEER_CONFIGS = [
    ("127.0.0.1", 14651), # e.g., Drone 2
    ("127.0.0.1", 14671)  # e.g., Drone 3
]

CHUNK_SIZE = 60000         
TIMEOUT_WINDOW = 90.0      

# Global state synchronization structures
stop_flag = threading.Event()
peer_models_dict = {}      # Maps drone_name -> model data
swarm_status = {}          # Maps drone_name -> "NEED_MODEL" or "COMPLETE"

# Helper function to get standardized name from port
def get_drone_name_by_port(port):
    if port == 14651: return "drone_1"
    if port == 14661: return "drone_2"
    if port == 14671: return "drone_3"
    return "unknown"

# Initialize swarm status tracking strictly for the 2 peers
for _, p_port in PEER_CONFIGS:
    p_name = get_drone_name_by_port(p_port)
    swarm_status[p_name] = "NEED_MODEL"

# --- LOCAL MODEL UTILITIES ---
def load_local_weights():
    try:
        gate_model = joblib.load(f'gate_model_2.pkl')
        sorter_model = joblib.load(f'sorter_model_2.pkl')
        global_scaler = joblib.load('scaler_2.pkl')
        return {
            'drone_identity': MY_DRONE_NAME,
            'gate_coefs': gate_model.coefs_,
            'gate_intercepts': gate_model.intercepts_,
            'sorter_coefs': sorter_model.coefs_,
            'sorter_intercepts': sorter_model.intercepts_
        }
    except FileNotFoundError as e:
        print(f"❌ Error: Could not find local model files for {MY_DRONE_NAME}: {e}")
        sys.exit(1)

def update_and_save_local_models(avg_weights):
    gate_model = joblib.load(f'gate_model_2.pkl')
    sorter_model = joblib.load(f'sorter_model_2.pkl')
    encoder = joblib.load('encoder_2.pkl')
    features = joblib.load('feature_columns_2.pkl')
    global_scaler = joblib.load('scaler_2.pkl')

    gate_model.coefs_ = avg_weights['gate_coefs']
    gate_model.intercepts_ = avg_weights['gate_intercepts']
    sorter_model.coefs_ = avg_weights['sorter_coefs']
    sorter_model.intercepts_ = avg_weights['sorter_intercepts']
    joblib.dump(gate_model, 'global_fed_gate_model.pkl')
    joblib.dump(sorter_model, 'global_fed_sorter_model.pkl')
    joblib.dump(global_scaler, 'global_fed_scaler.pkl')

    joblib.dump(encoder, 'global_fed_encoder.pkl')
    joblib.dump(features, 'global_fed_features.pkl')
    joblib.dump(global_scaler, 'global_fed_scaler.pkl')

    print("💾 Consolidated Global Federated Models saved locally!")

# --- TWO-WAY STATE BROADCASTER ---
def broadcast_loop(my_local_data):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    raw_data = pickle.dumps(my_local_data)
    chunks = [raw_data[i:i+CHUNK_SIZE] for i in range(0, len(raw_data), CHUNK_SIZE)]
    total_chunks = len(chunks)
    
    print(f"📡 Handshake Broadcaster active for {MY_DRONE_NAME.upper()}...")
    
    while not stop_flag.is_set():
        transfer_id = np.random.randint(1000, 100000)
        
        for peer_ip, peer_port in PEER_CONFIGS:
            peer_name = get_drone_name_by_port(peer_port)
            
            # 1. Send ACK if we already have this peer's model
            if peer_name in peer_models_dict:
                ack_header = struct.pack(">cI", b'A', transfer_id)
                payload = MY_DRONE_NAME.encode('utf-8')
                sock.sendto(ack_header + payload, (peer_ip, peer_port))
            
            # 2. Continually stream chunks if the peer hasn't acknowledged receiving OUR model
            if swarm_status.get(peer_name) != "COMPLETE":
                for chunk_idx, chunk in enumerate(chunks):
                    header = struct.pack(">cIIII", b'M', transfer_id, total_chunks, chunk_idx, len(chunk))
                    try:
                        sock.sendto(header + chunk, (peer_ip, peer_port))
                    except Exception:
                        pass
                    time.sleep(0.003) # Pacing window to stop socket congestion
                    
        time.sleep(1.5) 
    sock.close()

# --- CENTRAL RECEIVER LAYER ---
def receiver_engine():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((MY_IP, MY_PORT))
    sock.settimeout(1.0)
    
    transfers = {}
    start_time = time.time()
    
    while not stop_flag.is_set():
        # Check consensus rule: all peers must be marked COMPLETE
        all_synchronized = all(status == "COMPLETE" for status in swarm_status.values())
        if all_synchronized and len(peer_models_dict) == len(PEER_CONFIGS):
            print(f"\n🎯 3-Drone Swarm Consensus Achieved! {MY_DRONE_NAME.upper()} closing sync window.")

            for i in range(3):
                time.sleep(1)
                print(f"⌛ Finalizing... {10 - i}s remaining.")
            stop_flag.set()
            break
            
        if time.time() - start_time > TIMEOUT_WINDOW:
            print("⏳ Sync loop terminated via timeout window layout.")
            stop_flag.set()
            break
            
        try:
            packet, addr = sock.recvfrom(65535)
            if len(packet) < 5: continue
            
            packet_type = struct.unpack(">c", packet[:1])[0]
            
            # ACK Packet processing
            if packet_type == b'A':
                _, trans_id = struct.unpack(">cI", packet[:5])
                confirming_peer = packet[5:].decode('utf-8')
                if confirming_peer in swarm_status:
                    swarm_status[confirming_peer] = "COMPLETE"
                    print(f"📢 Confirmation: {confirming_peer.upper()} has safely processed our model parameters.")
                    
            # Model Chunk processing
            elif packet_type == b'M':
                if len(packet) < 17: continue
                _, transfer_id, total_chunks, chunk_idx, chunk_len = struct.unpack(">cIIII", packet[:17])
                chunk_data = packet[17:17+chunk_len]
                
                if transfer_id not in transfers:
                    transfers[transfer_id] = {'total': total_chunks, 'chunks': {}}
                    
                transfers[transfer_id]['chunks'][chunk_idx] = chunk_data
                
                if len(transfers[transfer_id]['chunks']) == total_chunks:
                    full_raw_data = b"".join([transfers[transfer_id]['chunks'][i] for i in range(total_chunks)])
                    peer_payload = pickle.loads(full_raw_data)
                    peer_identity = peer_payload.get('drone_identity', 'unknown')
                    
                    if peer_identity not in peer_models_dict and peer_identity != MY_DRONE_NAME:
                        peer_models_dict[peer_identity] = peer_payload
                        print(f"✅ Reassembled whole model from {peer_identity.upper()} ({len(peer_models_dict)}/2 collected)")
                        
                    del transfers[transfer_id]
        except socket.timeout:
            continue
            
    sock.close()

# --- MAIN ENGINE RUNTIME ---
if __name__ == "__main__":
    my_local_data = load_local_weights()
    
    rx_thread = threading.Thread(target=receiver_engine)
    rx_thread.start()
    
    tx_thread = threading.Thread(target=broadcast_loop, args=(my_local_data,))
    tx_thread.start()
    
    rx_thread.join()
    tx_thread.join()
    
    if len(peer_models_dict) < len(PEER_CONFIGS):
        print("❌ Sync failed to gather complete swarm data. Matrix averaging broken.")
        sys.exit(1)
        
    # 4. Federated Averaging Math Layer across the 3 drones
    global_fused_weights = {
        'gate_coefs': [np.mean([node['gate_coefs'][i] for node in [my_local_data] + list(peer_models_dict.values())], axis=0) for i in range(len(my_local_data['gate_coefs']))],
        'gate_intercepts': [np.mean([node['gate_intercepts'][i] for node in [my_local_data] + list(peer_models_dict.values())], axis=0) for i in range(len(my_local_data['gate_intercepts']))],
        'sorter_coefs': [np.mean([node['sorter_coefs'][i] for node in [my_local_data] + list(peer_models_dict.values())], axis=0) for i in range(len(my_local_data['sorter_coefs']))],
        'sorter_intercepts': [np.mean([node['sorter_intercepts'][i] for node in [my_local_data] + list(peer_models_dict.values())], axis=0) for i in range(len(my_local_data['sorter_intercepts']))]
    }
    
    update_and_save_local_models(global_fused_weights)
