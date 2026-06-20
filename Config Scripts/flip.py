import json
import os

CONFIG_FILE = "drones_config.json"

# Define our two target configurations
CONFIGS = {
    "normal": {
        "ns3_bin": "/home/adin/ardupilot/ns-3-dev/build/scratch/3-Leader-Follower-Drone-Mesh/ns3-dev-three_drone_mesh_normal-default",
        "parameters": "--o=/home/adin/QGroundControl/UAVLnQ/ns3-output --simTime=200"
    },
    "attacker": {
        "ns3_bin": "/home/adin/ardupilot/ns-3-dev/build/scratch/3-Leader-Follower-Drone-Mesh-with-attacker/ns3-dev-three_drone_mesh_normal_with_attacker-default",
        "parameters": "--o=/home/adin/QGroundControl/UAVLnQ/ns3-output --attack=ForceDisarm --attackTime=50 --simTime=200"
    }
}

def cycle_config():
    if not os.path.exists(CONFIG_FILE):
        print(f"Error: {CONFIG_FILE} not found!")
        return

    # 1. Load current JSON data
    with open(CONFIG_FILE, 'r') as f:
        data = json.load(f)

    current_bin = data.get("NS3_config", {}).get("ns3_bin", "")

    # 2. Determine what mode is next
    if CONFIGS["normal"]["ns3_bin"] in current_bin:
        next_mode = "attacker"
    else:
        next_mode = "normal"

    # 3. Update the fields
    data["NS3_config"]["ns3_bin"] = CONFIGS[next_mode]["ns3_bin"]
    data["NS3_config"]["parameters"] = CONFIGS[next_mode]["parameters"]

    # 4. Save the cleanly indented JSON back to disk
    with open(CONFIG_FILE, 'w') as f:
        json.dump(data, f, indent=4)

    print(f"🔄 Switched drone_config.json to [{next_mode.upper()}] mode successfully.")

if __name__ == "__main__":
    cycle_config()
