import subprocess
import time
import sys

def main():
    # Define the names of your execution scripts
    flip_script = "UAVLnQ/flip_2.py"
    init_script = "init_2.py"
    
    total_runs = 10

    print("========================================================")
    print(f" Starting Automated Simulation Loop ({total_runs} Cycles)")
    print("========================================================\n")

    for run_count in range(1, total_runs + 1):
        print(f"--- [RUN {run_count} / {total_runs}] ---")
        
	# 1. Step 1: Cycle the JSON configuration profile
        print(f"[{run_count}] Executing profile switcher configuration...")
        try:
            # We run 'flip_2.py' but force the terminal context inside 'UAVLnQ' during execution
            subprocess.run([sys.executable, "flip_2.py"], cwd="UAVLnQ", check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Error occurred running flip_2.py: {e}. Aborting loop.")
            break

        # Give the operating system file tables a brief moment to register the JSON write update
        time.sleep(1)

        # 2. Step 2: Boot up the core orchestrator and the 6 windows
        print(f"[{run_count}] Launching simulation stack orchestrator ({init_script})...")
        print(f"⚠️  This runner will now hold and wait for the 60-second runtime completion...")
        
        try:
            # subprocess.run holds this loop right here while init_2.py goes through its full
            # 60 second sleep timer and sweeps away the background processes.
            subprocess.run([sys.executable, init_script], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Error occurred running {init_script}: {e}. Aborting loop.")
            break

        print(f"✅ Run {run_count} successfully finished and swept clean.\n")
        
        # Cooldown sleep buffer to allow all system ports, network sockets, and 
        # virtual environment context stacks to comfortably settle before the next drop
        if run_count < total_runs:
            print("Sleeping for 5 seconds to clear networking buffer states...")
            time.sleep(5)

    print("========================================================")
    print(" All 5 automated evaluation runs completed successfully!")
    print("========================================================")

if __name__ == "__main__":
    main()
