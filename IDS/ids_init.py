import subprocess
import sys
import os

def run_script(script_path):
    """Runs a python script and waits for it to complete."""
    # Extract just the filename for cleaner logging
    script_name = os.path.basename(script_path)
    print(f"\n[Orchestrator] Starting: {script_name}")
    
    if not os.path.exists(script_path):
        print(f"[Error] Script not found at: {script_path}")
        return False

    try:
        # sys.executable ensures it uses the same Python environment
        result = subprocess.run([sys.executable, script_path], check=True)
        print(f"[Orchestrator] Finished: {script_name} successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[Error] {script_name} failed with exit code {e.returncode}.")
        return False

def main():
    # Check if the user provided the run number
    if len(sys.argv) < 2:
        print("Usage: python orchestrator.py <number>")
        print("Example: python orchestrator.py 1")
        sys.exit(1)

    # Get the number from the command line argument
    run_number = sys.argv[1]

    # Dynamically find the directory where THIS orchestrator script lives
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Construct absolute paths to the target scripts
    scripts_to_run = [
        os.path.join(base_dir, f"model_{run_number}.py"),
        os.path.join(base_dir, f"distributed_fedavg_{run_number}.py"),
        os.path.join(base_dir, f"ids_{run_number}.py")
    ]

    print(f"--- Starting Orchestration Pipeline for Run #{run_number} ---")
    print(f"[Orchestrator] Looking for scripts in: {base_dir}")

    # Run scripts sequentially
    for script_path in scripts_to_run:
        success = run_script(script_path)
        
        # Stop the pipeline if a script fails
        if not success:
            print("\n[Orchestrator] Pipeline aborted due to an error.")
            sys.exit(1)

    print("\n--- Pipeline Completed Successfully! ---")

if __name__ == "__main__":
    main()
