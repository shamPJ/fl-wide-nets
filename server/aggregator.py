from copy import deepcopy
from clients.trainer import Trainer

def run_federated(global_model, algorithm, clients_data, args, logger=None):
    trainer = Trainer(lr=args.lr)

    for rnd in range(args.num_rounds):
        client_weights = []
        client_sizes = []

        for client_loader in clients_data[:args.num_clients]:
            local_model = deepcopy(global_model)

            weights, loss = trainer.train(
                model=local_model,
                dataloader=client_loader,
                epochs=args.local_epochs,
                algo=algorithm,
                global_model=global_model
            )

            client_weights.append(weights)
            client_sizes.append(len(client_loader.dataset))

        new_global_weights = algorithm.aggregate(client_weights, client_sizes)
        global_model.load_state_dict(new_global_weights)

        if logger:
            logger.log_round(round_num=rnd, client_metrics=None, global_metrics=None)

        print(f"Round {rnd+1} completed")

    return global_model