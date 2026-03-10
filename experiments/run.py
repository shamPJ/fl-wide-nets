import argparse

from data.mnist_dirichlet import build_federated_dataloaders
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

    # --- data ---
    parser.add_argument("--alpha", type=float, default=0.1)

    # --- model ---
    parser.add_argument("--model", type=str, default="fnn")
    # parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--k", type=int, default=1, help="width scaling factor")
    parser.add_argument("--depth", type=int, default=2)

    # --- algorithm ---
    parser.add_argument("--algo", type=str, default="fedavg",
                        choices=["fedavg", "fedprox", "fedbn"])
    parser.add_argument("--mu", type=float, default=0.0, help="Proximal term for FedProx")

    # --- training ---
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=32)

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

    train_loaders, test_loaders = build_federated_dataloaders(
    num_clients=args.num_clients,
    alpha=args.alpha,
    batch_size=args.batch_size
    ) # list of PyTorch DataLoader objects
    # for i, (images, labels) in enumerate(train_loaders[0]):
    #     print(type(images))
    #     print(images.shape, labels.shape)

    train_features, _ = next(iter(train_loaders[0]))
    _, n_channels, img_height, img_width = train_features.shape
    n_features = img_height*img_width 

    # Build model 
    global_model = build_model(args)
    # print(global_model)

    # Build algorithm
    #algorithm = build_algorithm(args)
    # print(algorithm)

    # Run federated learning
    #run_federated(global_model, algorithm, clients_data, args)

if __name__ == "__main__":
    main()