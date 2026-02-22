import os
import json
from datetime import datetime

# logging_utils.py
import os
import json
from datetime import datetime

# Optional W&B import
try:
    import wandb
    _wandb_available = True
except ImportError:
    _wandb_available = False

class Logger:
    """
    Experiment logger for FL pipelines.
    Supports:
    - Local JSON logging (reproducibility)
    - Optional W&B tracking
    """
    def __init__(self, log_dir="experiments/results", experiment_name=None, use_wandb=False, wandb_project="FL_WideNets"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(self.log_dir, f"{experiment_name}.json")
        self.logs = {"rounds": []}
        
        self.use_wandb = use_wandb and _wandb_available
        if self.use_wandb:
            wandb.init(project=wandb_project, name=experiment_name)
            print("[Logger] W&B tracking enabled.")
        elif use_wandb and not _wandb_available:
            print("[Logger] W&B requested but not installed. Proceeding with local logging only.")

    def log_round(self, round_num, client_metrics=None, global_metrics=None):
        """
        Log metrics for a single federated round.
        
        Args:
            round_num (int): Round index
            client_metrics (list of dicts): Metrics per client
            global_metrics (dict): Metrics for global model
        """
        round_log = {
            "round": round_num,
            "client_metrics": client_metrics or [],
            "global_metrics": global_metrics or {}
        }
        self.logs["rounds"].append(round_log)
        
        # Log to W&B
        if self.use_wandb:
            wandb_metrics = {"round": round_num}
            # Flatten client metrics for W&B logging
            for i, cm in enumerate(client_metrics or []):
                for k, v in cm.items():
                    wandb_metrics[f"client_{i}_{k}"] = v
            # Add global metrics
            for k, v in (global_metrics or {}).items():
                wandb_metrics[f"global_{k}"] = v
            wandb.log(wandb_metrics)
    
    def save(self):
        """Save all logs to JSON file."""
        with open(self.log_file, "w") as f:
            json.dump(self.logs, f, indent=4)
        print(f"[Logger] Logs saved to {self.log_file}")
        
        if self.use_wandb:
            wandb.finish()


        



    
