# fl_wide_nets/data/mnist_dirichlet.py

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

 
def dirichlet_partition(targets, num_clients, alpha):
    """
    Partition indices of targets among clients using Dirichlet distribution.
    """
    targets = np.array(targets)
    num_classes = len(np.unique(targets))

    class_indices = [np.where(targets == y)[0] for y in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for idxs in class_indices:
        np.random.shuffle(idxs)

        proportions = np.random.dirichlet(alpha * np.ones(num_clients)) # ret prob simplex
        proportions = proportions / proportions.sum() # just in case normalization

        split_points = (np.cumsum(proportions) * len(idxs)).astype(int)[:-1]
        splits = np.split(idxs, split_points)

        for i in range(num_clients):
            client_indices[i].extend(splits[i])

    return client_indices


def build_federated_dataloaders(num_clients, alpha, batch_size=32):
    """
    Build training and test DataLoaders per client.
    Returns:
        train_loaders: list of DataLoader
        test_loaders: list of DataLoader
    """
    transform = transforms.Compose([transforms.ToTensor()])

    # Download MNIST
    trainset = torchvision.datasets.MNIST( # returns PyTorch Dataset object
        root="data",
        train=True,
        download=True,
        transform=transform
    )
    testset = torchvision.datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    # Partition training set
    # list of lists with idx for each client
    train_client_indices = dirichlet_partition(
        trainset.targets,
        num_clients,
        alpha
    )

    # Partition test set
    test_client_indices = dirichlet_partition(
        testset.targets,
        num_clients,
        alpha
    )

    train_loaders = []
    for idxs in train_client_indices:
        subset = Subset(trainset, idxs) # Memory-efficient fetching of idx from orig dataset
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
        train_loaders.append(loader)

    test_loaders = []
    for idxs in test_client_indices:
        subset = Subset(testset, idxs)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
        test_loaders.append(loader)

    return train_loaders, test_loaders