class BaseAlgorithm:
    """Abstract base class for FL algorithms with standardized hooks."""

    def on_train_start(self, model):
        """Hook before local training starts."""
        pass

    def modify_loss(self, loss, model, global_model):
        """Hook to modify loss (e.g., FedProx)."""
        return loss

    def on_train_end(self, model):
        """Hook after local training ends."""
        pass

    def aggregate(self, client_weights, client_sizes):
        """Aggregate client weights into a new global model."""
        raise NotImplementedError("Must implement aggregate method")