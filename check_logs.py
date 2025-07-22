

import os
import glob
from tensorboard.backend.event_processing import event_accumulator

LOG_DIR = "C:\Hriday\RL with montezuma's revenge\logs"

def check_latest_log_file():
    """Finds the latest run and lists all scalar tags in its event file."""
    try:
        list_of_dirs = glob.glob(os.path.join(LOG_DIR, '*'))
        if not list_of_dirs:
            print(f"Error: No run directories found in {LOG_DIR}")
            return

        latest_dir = max(list_of_dirs, key=os.path.getmtime)
        print(f"Inspecting latest run directory: {os.path.basename(latest_dir)}")

        event_files = glob.glob(os.path.join(latest_dir, 'events.out.tfevents.*'))
        if not event_files:
            print(f"Error: No event file found in {latest_dir}")
            return
        
        event_file = event_files[0]
        print(f"Found event file: {os.path.basename(event_file)}")

        # Load the event file to check its contents
        ea = event_accumulator.EventAccumulator(
            event_file,
            size_guidance={event_accumulator.SCALARS: 0}  # Load all scalar data
        )
        ea.Reload()

        tags = ea.Tags()['scalars']
        print("\n--- Available Scalar Graphs ---")
        if not tags:
            print("(No scalar graphs found in the log file)")
        else:
            for tag in sorted(tags):
                print(f"- {tag}")
        print("-----------------------------")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    check_latest_log_file()

