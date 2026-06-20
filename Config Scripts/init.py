import subprocess
import os
import time

# Change this if you use a different terminal emulator (e.g., 'xfce4-terminal', 'konsole')
TERMINAL_CMD = "gnome-terminal -- bash -c"

def run_in_terminal(command, title="Process"):
    """
    Spawns a new terminal window, sets a title, runs the command, 
    and keeps the window open if the command exits or crashes.
    """
    # Wrapping the command to set the window title and keep bash open at the end
    full_cmd = f'{TERMINAL_CMD} "echo -ne \'\\033]0;{title}\\007\'; {command}; exec bash"'
    return subprocess.Popen(full_cmd, shell=True)

def main():
    # Verify paths before starting to avoid empty terminal frustrations
    qgc_path = "./QGroundControl-x86_64.AppImage"
    if not os.path.exists(qgc_path):
        print(f"Warning: {qgc_path} not found in the current directory.")
    if not os.path.exists("UAVLnQ"):
        print("Warning: 'UAVLnQ' directory not found in the current directory.")

    print("Launching 6 terminal windows...")

    # -------------------------------------------------------------------------
    # Terminal 1 - Drone 1 (Leader)
    # -------------------------------------------------------------------------
    cmd1 = "sim_vehicle.py -v ArduCopter -I0 --sysid=1 --console --out=udp:127.0.0.1:14551 --out=udp:127.0.0.1:14552 --out=udp:127.0.0.1:14553"
    run_in_terminal(cmd1, "Drone 1 (Leader)")

    time.sleep(5)
    # -------------------------------------------------------------------------
    # Terminal 2 - Drone 2 (Follower)
    # -------------------------------------------------------------------------
    cmd2 = "sim_vehicle.py -v ArduCopter -I1 --sysid=2 --console --out=udp:127.0.0.1:14561 --out=udp:127.0.0.1:14562 --out=udp:127.0.0.1:14563"
    run_in_terminal(cmd2, "Drone 2 (Follower)")

    time.sleep(5)
    # -------------------------------------------------------------------------
    # Terminal 3 - Drone 3 (Follower)
    # -------------------------------------------------------------------------
    cmd3 = "sim_vehicle.py -v ArduCopter -I2 --sysid=3 --console --out=udp:127.0.0.1:14571 --out=udp:127.0.0.1:14572 --out=udp:127.0.0.1:14573"
    run_in_terminal(cmd3, "Drone 3 (Follower)")

    # Give the SITL instances a quick moment to start initializing
    time.sleep(2)

    # -------------------------------------------------------------------------
    # Terminal 4 - Mission Controller
    # -------------------------------------------------------------------------
    cmd4 = "cd UAVLnQ && source .venv/bin/activate && python connect.py"
    run_in_terminal(cmd4, "UAVLnQ - Mission Controller")

    # -------------------------------------------------------------------------
    # Terminal 5 - MAVLink Parser
    # -------------------------------------------------------------------------
    cmd5 = "cd UAVLnQ && source .venv/bin/activate && python Mavlink-NS3-Parser.py"
    run_in_terminal(cmd5, "UAVLnQ - MAVLink Parser")

    # -------------------------------------------------------------------------
    # Terminal 6 - Launch QGroundControl
    # -------------------------------------------------------------------------
    cmd6 = f"{qgc_path}"
    run_in_terminal(cmd6, "QGroundControl")

    print("All 6 terminals have been commanded to open.")
    print("You can close this main orchestrator script safely; the windows will remain open.")

if __name__ == "__main__":
    main()
