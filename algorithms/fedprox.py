from algorithms.base_algorithm import BaseAlgorithm

class FedProx(BaseAlgorithm):
    def __init__(self, mu):
        self.mu = mu

    def modify_loss(self, loss, model, global_model):
        prox = 0.0
        for w, w_global in zip(model.parameters(), global_model.parameters()):
            prox += ((w - w_global) ** 2).sum()
        return loss + (self.mu / 2) * prox

    def aggregate(self, client_weights, client_sizes):
        # same as FedAvg
        total_size = sum(client_sizes)
        agg = {}
        for key in client_weights[0].keys():
            agg[key] = sum(w[key] * s for w, s in zip(client_weights, client_sizes)) / total_size
        return agg