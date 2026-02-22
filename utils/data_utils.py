import torch
from torch.utils.data import random_split

def partition_dataset(dataset, num_clients):
    """Split dataset into equal parts for clients"""
    lengths = [len(dataset)//num_clients]*num_clients
    remainder = len(dataset) - sum(lengths)
    for i in range(remainder):
        lengths[i] += 1
    return random_split(dataset, lengths)

