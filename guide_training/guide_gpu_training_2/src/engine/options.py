"""Workstation options shared by the launcher and training script."""


def add_experiment_options(parser):
    parser.add_argument("--prefetch", action="store_true",
                        help="Prepare one batch ahead in a CPU thread during training and validation (requires --num-workers 0)")
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet18")
    parser.add_argument("--flir-fold", type=int, choices=range(3), help="Development fold, keeping the FLIR test video fixed")
    parser.add_argument("--align-flir", action="store_true", help="Register thermal edges to RGB before fusion")
    parser.add_argument("--geometric", action="store_true", help="Apply synchronized scale, translation and cropping")
    parser.add_argument("--sampling", choices=("shuffle", "source", "source-class"), default="shuffle")
    parser.add_argument("--box-loss", choices=("iou", "giou", "diou"), default="iou")
    parser.add_argument("--p2", action="store_true", help="Add a stride-4 detection scale")
    parser.add_argument("--selection-metric", choices=("auto", "map50", "map50-95", "loss"), default="auto",
                        help="Auto uses mAP50 for dense detection and loss for joint supervision")
    parser.add_argument("--lr-patience", type=int, default=4, help="Plateau epochs before reducing learning rate")
    parser.add_argument("--simulate-weather", action="store_true", help="Learn seven simulated conditions from RGB perturbations")
    parser.add_argument("--fmb-root", help="Location of FMB train.zip for auxiliary native 15-class segmentation")
