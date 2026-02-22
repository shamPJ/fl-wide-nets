from algorithms.base_algorithm import BaseAlgorithm

class FedBN(BaseAlgorithm):
    def aggregate(self, client_weights, client_sizes):
        """Average all weights except batchnorm layers."""
        total_size = sum(client_sizes)
        agg = {}
        for key in client_weights[0].keys():
            if "bn" in key.lower():
                # keep the first client’s BN params (stay local)
                agg[key] = client_weights[0][key]
            else:
                agg[key] = sum(w[key] * s for w, s in zip(client_weights, client_sizes)) / total_size
        return agg