import torch

class Trainer:
    def __init__(self, lr=0.01):
        self.lr = lr

    def train(self, model, dataloader, epochs, algo=None, global_model=None):
        """Generic local training with optional hooks."""
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        criterion = torch.nn.CrossEntropyLoss()

        if algo:
            algo.on_train_start(model)

        for _ in range(epochs):
            for x, y in dataloader:
                optimizer.zero_grad()
                outputs = model(x)
                loss = criterion(outputs, y)
                if algo:
                    loss = algo.modify_loss(loss, model, global_model)
                loss.backward()
                optimizer.step()

        if algo:
            algo.on_train_end(model)

        return model.state_dict(), loss.item()