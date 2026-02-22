from algorithms.base_algorithm import BaseAlgorithm

class FedAvg(BaseAlgorithm):
    def aggregate(self, client_weights, client_sizes):
        total_size = sum(client_sizes)
        agg = {}
        for key in client_weights[0].keys():
            agg[key] = sum(w[key] * s for w, s in zip(client_weights, client_sizes)) / total_size
        return agg