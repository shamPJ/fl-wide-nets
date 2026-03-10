fl_wide_nets/
│
├── models/
│   ├── wide_net.py
│   └── factory.py
│
├── algorithms/
│   ├── fedavg.py
│   ├── fedprox.py
│   └── factory.py
│
├── client/
│   └── trainer.py
│
├── server/
│   └── aggregator.py
│
├── utils/
│   ├── logging.py
│   └── metrics.py
│
├── experiments/
│   └── run.py        # argparse entry point
│
└── data/
    └── mnist_dirichlet.py        
