from models.wide_net import WideNet

def build_model(args):
    if args.model == "widenet":
        return WideNet(
            input_dim=100,
            output_dim=10,
            width=args.width,
            depth=args.depth,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
def build_model(args, input_dim=None, in_channels=None, img_size=None):

    if args.model == "fnn":
        return FNN(
            input_dim=input_dim,
            width=args.width,
            depth=args.depth,
            num_classes=10
        )

    elif args.model == "cnn":
        return CNN(
            in_channels=in_channels,
            num_classes=10
        )

    elif args.model == "widenet":
        return WideNet(
            input_dim=input_dim,
            width=args.width,
            depth=args.depth,
            num_classes=10
        )

    else:
        raise ValueError(f"Unknown model: {args.model}")