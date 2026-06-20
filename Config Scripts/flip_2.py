import json
import os

CONFIG_FILE = "drones_config.json"

# Base configuration paths
ATTACKER_BIN = "/home/adin/ardupilot/ns-3-dev/build/scratch/3-Leader-Follower-Drone-Mesh-with-attacker/ns3-dev-three_drone_mesh_normal_with_attacker-default"
OUTPUT_DIR = "/home/adin/QGroundControl/UAVLnQ/ns3-output"

# Ordered list of all attack parameters provided
ATTACK_LIST = [
    {"name": "ForceDisarm", "param": "--attack=ForceDisarm"},
    {"name": "FlightTermination", "param": "--attack=FlightTermination"},
    {"name": "ForceRTL", "param": "--attack=ForceRTL"},
    {"name": "SpeedManipulation", "param": "--attack=SpeedManipulation"},
    {"name": "HomePositionHijack", "param": "--attack=HomePositionHijack"},
    {"name": "MissionInjection", "param": "--attack=MissionInjection"},
    {"name": "GPSSpoofing", "param": "--attack=GPSSpoofing"},
    {"name": "HeartbeatFlood", "param": "--attack=HeartbeatFlood"},
    {"name": "BatterySpoofing", "param": "--attack=BatterySpoofing"},
    {"name": "QGCLocationSpoofing", "param": "--attack=QGCLocationSpoofing"},
    {"name": "GhostDroneFlood", "param": "--attack=GhostDroneFlood"}
]

def cycle_config():
    if not os.path.exists(CONFIG_FILE):
        print(f"Error: {CONFIG_FILE} not found!")
        return

    # 1. Load current JSON config
    with open(CONFIG_FILE, 'r') as f:
        data = json.load(f)

    # Initialize NS3_config elements if missing
    if "NS3_config" not in data:
        data["NS3_config"] = {}

    current_idx = data["NS3_config"].get("last_attack_index", -1)

    # 2. Linear Progression State Machine (Skipping Normal Mode entirely)
    # Automatically move to the next sequential attack index in the list
    next_idx = (current_idx + 1) % len(ATTACK_LIST)
    selected_attack = ATTACK_LIST[next_idx]
    
    # Force application binary to always point to the attacker module
    data["NS3_config"]["ns3_bin"] = ATTACKER_BIN
    data["NS3_config"]["parameters"] = f"--o={OUTPUT_DIR} {selected_attack['param']} --attackTime=50 --simTime=200"
    data["NS3_config"]["last_attack_index"] = next_idx
    
    print(f"💥 Multi-Attack Cycle -> Mode: {selected_attack['name']} (Index {next_idx + 1}/{len(ATTACK_LIST)})")

    # 3. Write data adjustments back to the configuration file
    with open(CONFIG_FILE, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    cycle_config()
