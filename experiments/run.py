import argparse

from models.factory import build_model
from algorithms.fedavg import FedAvg
from algorithms.fedprox import FedProx
from algorithms.fedbn import FedBN
from server.aggregator import run_federated


def parse_args():
    parser = argparse.ArgumentParser(description="Run Federated Learning experiment")

    # --- experiment ---
    parser.add_argument("--num_rounds", type=int, default=5)
    parser.add_argument("--num_clients", type=int, default=3)

    # --- model ---
    parser.add_argument("--model", type=str, default="widenet")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=2)

    # --- algorithm ---
    parser.add_argument("--algo", type=str, default="fedavg",
                        choices=["fedavg", "fedprox", "fedbn"])
    parser.add_argument("--mu", type=float, default=0.0, help="Proximal term for FedProx")

    # --- training ---
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)

    return parser.parse_args()


def build_algorithm(args):
    """Map string to algorithm class."""
    if args.algo == "fedavg":
        return FedAvg()
    elif args.algo == "fedprox":
        return FedProx(mu=args.mu)
    elif args.algo == "fedbn":
        return FedBN()
    else:
        raise ValueError(f"Unknown algorithm: {args.algo}")


def main():
    args = parse_args()

    # Placeholder for client dataloaders
    clients_data = [...]  # list of PyTorch DataLoader objects

    # Build model dynamically
    global_model = build_model(args)

    # Build algorithm based on argparse
    algorithm = build_algorithm(args)

    # Run federated learning
    run_federated(global_model, algorithm, clients_data, args)


if __name__ == "__main__":
    main()