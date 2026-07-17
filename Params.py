import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Run STLLMRec.")
    parser.add_argument('--seed', type=int, default=2024,
                        help='Random seed.')
    parser.add_argument('--dataset', nargs='?', default='dbbook2014',
                        help='Choose a dataset from {dbbook2014, book-crossing, ml1m}')
    parser.add_argument("--gpu_id", type=int, default=0, help="gpu id")
    parser.add_argument('--norm', type=bool, default=True)
    parser.add_argument(
        '--config_path',
        type=str,
        default=None,
        help='Optional path to a JSON config file for hyperparameter tuning trials.',
    )
    parser.add_argument(
        '--metrics_out',
        type=str,
        default=None,
        help='Optional path to write best test metrics as JSON after training.',
    )
    parser.add_argument(
        '--diffusion_hard_neg_weight',
        type=float,
        default=None,
        help='Optional override for diffusion hard negative weight.',
    )
    parser.add_argument(
        '--igrl_num_clusters',
        type=int,
        default=None,
        help='Optional override for the KMeans K used by interest graph RL reconstruction.',
    )
    parser.add_argument(
        '--checkpoint_dir',
        type=str,
        default='checkpoints',
        help='Directory used to save latest/best checkpoints.',
    )
    parser.add_argument(
        '--checkpoint_interval',
        type=int,
        default=1,
        help='Save a latest checkpoint every N epochs. Set to 0 to disable periodic saves.',
    )
    parser.add_argument(
        '--resume_checkpoint',
        type=str,
        default=None,
        help='Path to a checkpoint file for resuming training.',
    )
    parser.add_argument(
        '--disable_checkpoint',
        action='store_true',
        help='Disable checkpoint saving.',
    )

    args = parser.parse_args()
    return args

args = parse_args()

try:
    import torch

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if args.gpu_id < 0 or args.gpu_id >= gpu_count:
            args.gpu_id = 0
except Exception:
    pass
