import os
import glob
import re
import pandas as pd
import numpy as np
from datetime import datetime
from scapy.all import PcapReader

TELEMETRY_DIR = "/home/adin/QGroundControl/UAVLnQ/logs"
NETWORK_DIR = "/home/adin/QGroundControl/UAVLnQ/ns3-output"
OUTPUT_DIR = "/home/adin/QGroundControl/UAVLnQ/fused-dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_pcap_meta(filepath):
    filename = os.path.basename(filepath)
    match = re.search(r'_(\d{8})_(\d{6})-(\d+)-', filename)
    if match:
        dt_str = f"{match.group(1)}_{match.group(2)}"
        dt_obj = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")
        node_idx = int(match.group(3)) + 1 # 0-indexed node -> 1-indexed Drone
        return dt_obj, node_idx
    return None, None

def extract_csv_meta(filepath):
    filename = os.path.basename(filepath)
    match = re.search(r'drone_(\d+)_log_(\d{8}_\d{6})', filename)
    if match:
        node_idx = int(match.group(1))
        dt_obj = datetime.strptime(match.group(2), "%Y%m%d_%H%M%S")
        return dt_obj, node_idx
    return None, None

def extract_network_features(pcap_path):
    """Parses a PCAP file sequentially to extract second-by-second network traffic metrics."""
    print(f"   ⏳ Analyzing packets in {os.path.basename(pcap_path)}...")
    time_bins = {}
    
    try:
        with PcapReader(pcap_path) as pcap_reader:
            for pkt in pcap_reader:
                # Use absolute packet timestamp scaled down to 1-second intervals
                pkt_time = int(float(pkt.time))
                pkt_size = len(pkt)
                
                if pkt_time not in time_bins:
                    time_bins[pkt_time] = {'packet_count': 0, 'byte_count': 0}
                
                time_bins[pkt_time]['packet_count'] += 1
                time_bins[pkt_time]['byte_count'] += pkt_size
    except Exception as e:
        print(f"   ⚠️ Warning reading PCAP: {e}")
        
    # Convert dictionary to DataFrame sorted by timeline seconds
    net_df = pd.DataFrame.from_dict(time_bins, orient='index').sort_index()
    net_df = net_df.reset_index().rename(columns={'index': 'sim_second'})
    return net_df

# --- STEP 1: Discovery & Dynamic Pair Mapping ---
pcap_files = glob.glob(os.path.join(NETWORK_DIR, "*.pcap"))
csv_files = glob.glob(os.path.join(TELEMETRY_DIR, "drone_*_log_*.csv"))

print(f"🔍 Found {len(pcap_files)} network captures and {len(csv_files)} telemetry logs.")
print("⛓️ Mapping execution windows...")

mapped_pairs = []
for pcap in pcap_files:
    pcap_time, pcap_node = extract_pcap_meta(pcap)
    if not pcap_time or pcap_node > 3: 
        continue # Skip pure attacker logs
        
    best_match = None
    min_delta = float('inf')
    
    for csv in csv_files:
        csv_time, csv_node = extract_csv_meta(csv)
        if pcap_node == csv_node:
            delta = abs((pcap_time - csv_time).total_seconds())
            if delta < min_delta and delta < 30:
                min_delta = delta
                best_match = csv
                
    if best_match:
        mapped_pairs.append({'pcap': pcap, 'csv': best_match, 'node': pcap_node})

print(f"✅ Successfully cross-referenced {len(mapped_pairs)} parallel data streams.\n")

# --- STEP 2: Extraction and Fused File Compilation ---
print("🚀 Beginning Data Fusion Layer Processing...")
for pair in mapped_pairs:
    print(f"\n🧵 Processing Pair for Drone_{pair['node']}:")
    print(f"   [Telemetry] -> {os.path.basename(pair['csv'])}")
    print(f"   [Network]   -> {os.path.basename(pair['pcap'])}")
    
    # 1. Parse and compile the network parameters from the PCAP
    net_features = extract_network_features(pair['pcap'])
    if net_features.empty:
        print("   ❌ No network packet profiles extracted. Skipping pair.")
        continue
        
# 2. Read corresponding telemetry tracking records
    telemetry_df = pd.read_csv(pair['csv'])
    
    # Force conversion of timestamp column to numeric values. 
    # If your timestamps contain actual date strings, errors='coerce' gracefully flags them for fallback handling.
    telemetry_df['timestamp_numeric'] = pd.to_numeric(telemetry_df['timestamp'], errors='coerce')
    
    # Fallback: If strings are datetime stamps, parse them to datetime objects and calculate epoch seconds
    if telemetry_df['timestamp_numeric'].isnull().any():
        telemetry_df['timestamp_datetime'] = pd.to_datetime(telemetry_df['timestamp'])
        # Convert to unix timestamp float seconds
        telemetry_df['timestamp_numeric'] = telemetry_df['timestamp_datetime'].view('int64') // 10**9
    
    # Create an explicit monotonic row identifier mapping to chronological simulation seconds
    telemetry_df = telemetry_df.sort_values(by='timestamp_numeric').reset_index(drop=True)
    
    # Calculate the timeline relative second cleanly
    telemetry_df['sim_second'] = (telemetry_df['timestamp_numeric'] - telemetry_df['timestamp_numeric'].min()).astype(int)
    
    # Cleanup temporary conversion column
    telemetry_df = telemetry_df.drop(columns=['timestamp_numeric'], errors='ignore')
    if 'timestamp_datetime' in telemetry_df.columns:
        telemetry_df = telemetry_df.drop(columns=['timestamp_datetime'])
    
    # 3. Fuse arrays via left-join on relative run-time seconds
    fused_df = pd.merge(telemetry_df, net_features, on='sim_second', how='left')
    
    # Clean up empty intervals (e.g. seconds with no captured telemetry transmissions)
    fused_df['packet_count'] = fused_df['packet_count'].fillna(0)
    fused_df['byte_count'] = fused_df['byte_count'].fillna(0)
    
    # Drop temporary sequence key
    fused_df = fused_df.drop(columns=['sim_second'])
    
    # Save the cross-referenced data frame out to the production folder
    out_filename = f"fused_drone_{pair['node']}_" + os.path.basename(pair['csv']).split('_log_')[1]
    fused_df.to_csv(os.path.join(OUTPUT_DIR, out_filename), index=False)
    print(f"   💾 Saved fused dataset: {out_filename} -> Shape: {fused_df.shape}")

print(f"\n🎉 All operations complete! Balanced, cross-referenced data ready at: {OUTPUT_DIR}")
