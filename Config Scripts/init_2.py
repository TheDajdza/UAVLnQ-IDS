import subprocess
import os
import time
import signal

# The independent terminal window flag
TERMINAL_CMD = "gnome-terminal --disable-factory --"

def run_in_terminal(command, title="Process"):
    full_cmd = f'{TERMINAL_CMD} bash -c "echo -ne \'\\033]0;{title}\\007\'; {command}; exec bash"'
    return subprocess.Popen(full_cmd, shell=True, preexec_fn=os.setsid)

def main():
    processes = []

    # Verify paths before starting
    qgc_path = "./QGroundControl-x86_64.AppImage"
    if not os.path.exists(qgc_path):
        print(f"Warning: {qgc_path} not found in the current directory.")
    if not os.path.exists("UAVLnQ"):
        print("Warning: 'UAVLnQ' directory not found in the current directory.")

    print("Launching 6 isolated terminal windows...")

    # -------------------------------------------------------------------------
    # Terminal 1, 2, 3 - Drones SITL
    # -------------------------------------------------------------------------
    cmd1 = "sim_vehicle.py -v ArduCopter -I0 --sysid=1 --console --out=udp:127.0.0.1:14551 --out=udp:127.0.0.1:14552 --out=udp:127.0.0.1:14553"
    processes.append(run_in_terminal(cmd1, "Drone 1 (Leader)"))
    time.sleep(5)
    
    cmd2 = "sim_vehicle.py -v ArduCopter -I1 --sysid=2 --console --out=udp:127.0.0.1:14561 --out=udp:127.0.0.1:14562 --out=udp:127.0.0.1:14563"
    processes.append(run_in_terminal(cmd2, "Drone 2 (Follower)"))
    time.sleep(5)


    
    cmd3 = "sim_vehicle.py -v ArduCopter -I2 --sysid=3 --console --out=udp:127.0.0.1:14571 --out=udp:127.0.0.1:14572 --out=udp:127.0.0.1:14573"
    processes.append(run_in_terminal(cmd3, "Drone 3 (Follower)"))
    time.sleep(5)

    

    # -------------------------------------------------------------------------
    # Terminal 4, 5, 6 - Controllers, Parsers, and UI
    # -------------------------------------------------------------------------
    cmd4 = "cd UAVLnQ && source .venv/bin/activate && python connect.py"
    processes.append(run_in_terminal(cmd4, "UAVLnQ - Mission Controller"))

    cmd5 = "cd UAVLnQ && source .venv/bin/activate && python Mavlink-NS3-Parser.py"
    processes.append(run_in_terminal(cmd5, "UAVLnQ - MAVLink Parser"))

    cmd6 = f"{qgc_path}"
    processes.append(run_in_terminal(cmd6, "QGroundControl"))
    time.sleep(20)

    ids1 = "python UAVLnQ/fused-dataset/ids_init.py 1"
    processes.append(run_in_terminal(ids1, "IDS 1"))

    ids2 = "python UAVLnQ/fused-dataset/ids_init.py 2" 
    processes.append(run_in_terminal(ids2, "IDS 2")) 

    ids3 = "python UAVLnQ/fused-dataset/ids_init.py 3" 
    processes.append(run_in_terminal(ids3, "IDS 3")) 



    print("\n========================================================")
    print("All 6 terminals are tracked successfully.")
    print("System will automatically close in 60 seconds.")
    print("========================================================\n")

    try:
        time.sleep(110)
        reason_for_exit = "Timeout reached (1 minute)"
    except KeyboardInterrupt:
        reason_for_exit = "Ctrl+C signal received"

    # -------------------------------------------------------------------------
    # Teardown / Cleanup Execution Phase
    # -------------------------------------------------------------------------
    print(f"\n[!] Triggering Teardown: {reason_for_exit}.")
    print("Step 1: Closing gnome-terminal windows...")
    
    for p in processes:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass

    # Give the OS a brief split-second to drop the window sockets
    time.sleep(0.5)

    print("Step 2: Hunting lingering background SITL processes...")
    subprocess.run(["pkill", "-9", "-f", "arducopter"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-9", "-f", "mavproxy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print("Step 3: Hunting rogue ns-3 simulation binaries and xterm display windows...")
    # This captures both the underlying running ns-3 binary string and its wrapper xterm instance
    subprocess.run(["pkill", "-9", "-f", "ns3-dev"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print("Cleanup complete. Everything has been completely wiped from memory.")

if __name__ == "__main__":
    main()
