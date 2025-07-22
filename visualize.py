
import pandas as pd
import matplotlib.pyplot as plt
import os
from tensorboard.backend.event_processing import event_accumulator

# --- Configuration ---
# You might need to change this to the specific run you want to visualize
LOG_DIR = "C:\Hriday\RL with montezuma's revenge\logs"

def plot_rewards(run_dir):
    """
    Loads TensorBoard event files and plots the episodic return.
    """
    # Find the event file
    event_file = None
    for f in os.listdir(run_dir):
        if f.startswith("events.out.tfevents"):
            event_file = os.path.join(run_dir, f)
            break
    
    if not event_file:
        print(f"No event file found in {run_dir}")
        return

    # Load the data
    ea = event_accumulator.EventAccumulator(event_file,
        size_guidance={
            event_accumulator.SCALARS: 0,
        })
    ea.Reload()

    if 'charts/episodic_return' not in ea.Tags()['scalars']:
        print(f"No episodic_return data found in {event_file}")
        return

    # Extract the data to a pandas DataFrame
    df = pd.DataFrame(ea.Scalars('charts/episodic_return'))

    # Plotting
    plt.figure(figsize=(10, 5))
    plt.plot(df['step'], df['value'], label='Episodic Return')
    plt.title(f'Episodic Return over Time ({os.path.basename(run_dir)})')
    plt.xlabel('Training Steps')
    plt.ylabel('Return')
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    # By default, plot the most recent run
    try:
        all_runs = [os.path.join(LOG_DIR, d) for d in os.listdir(LOG_DIR)]
        latest_run = max(all_runs, key=os.path.getmtime)
        print(f"Plotting data for the latest run: {latest_run}")
        plot_rewards(latest_run)
    except (ValueError, FileNotFoundError):
        print(f"No log files found in {LOG_DIR}. Please run train.py first.")

