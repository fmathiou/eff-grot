import argparse
import random
from collections import defaultdict
from functools import partial

import torch
from torchvision.transforms import Compose, Resize, ToTensor

from dataset import CO3DDataset, LinemodDataset
from main import (
    PoseTransformer,
    ViewEncoder,
    eval_pose,
    get_latent_dim,
)


def get_parser():
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument("--model", default=None, type=str)
    parser.add_argument("--img_size", default=64, type=int)
    parser.add_argument("--embed_dim", default=256, type=int)
    parser.add_argument("--depth", default=6, type=int)
    parser.add_argument(
        "--degree",
        nargs="+",
        default=[5],
        type=float,
        help="Rotation accuracy thresholds in degrees",
    )
    parser.add_argument("--num_heads", default=4, type=int)
    parser.add_argument("--n_reference", type=int, required=True)

    parser.add_argument(
        "--dataset",
        choices=["linemod", "co3d"],
        default="linemod",
    )
    parser.add_argument(
        "--pretrained_weights",
        choices=["mae", "dino_small", "dinov2_base"],
        default=None,
    )
    parser.add_argument(
        "--vae",
        choices=["taesd", "stable_diffusion"],
        default="taesd",
    )

    parser.add_argument("--mask_background", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--use_allo", action="store_true")
    parser.add_argument("--fps", action="store_true")
    parser.add_argument("--quat", action="store_true")
    parser.add_argument("--in_plane_aug", action="store_true")
    parser.add_argument("--n_init", default=8, type=int)
    parser.add_argument("--eval_times", default=1, type=int)

    return parser


def average_results(dict_list):
    first = dict_list[0]
    avg_dict = {}

    if isinstance(first, dict) and all(isinstance(v, dict) for v in first.values()):
        for deg in first.keys():
            sum_dict = defaultdict(float)
            count_dict = defaultdict(int)
            for d in dict_list:
                for key, value in d[deg].items():
                    sum_dict[key] += value
                    count_dict[key] += 1
            avg_dict[deg] = {k: sum_dict[k] / count_dict[k] for k in sum_dict}
    else:
        sum_dict = defaultdict(float)
        count_dict = defaultdict(int)
        for d in dict_list:
            for key, value in d.items():
                sum_dict[key] += value
                count_dict[key] += 1
        avg_dict = {k: sum_dict[k] / count_dict[k] for k in sum_dict}

    return avg_dict


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = args.img_size
    pose_dim = 4 if args.quat else 6
    latent_dim = get_latent_dim(args.img_size)

    embed_dim_dict = {"mae": 768, "dinov2_base": 768, "dino_small": 384}
    depth_dict = {"mae": 12, "dinov2_base": 12, "dino_small": 12}
    num_heads_dict = {"mae": 12, "dinov2_base": 12, "dino_small": 6}

    if args.pretrained_weights is not None:
        embed_dim = embed_dim_dict[args.pretrained_weights]
        depth = depth_dict[args.pretrained_weights]
        num_heads = num_heads_dict[args.pretrained_weights]
    else:
        embed_dim = args.embed_dim
        depth = args.depth
        num_heads = args.num_heads

    model = PoseTransformer(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=4,
        num_views=args.n_reference,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        pose_dim=pose_dim,
        latent_dim=latent_dim,
    )

    if args.model is not None:
        state_dict = torch.load(
            f"Pose_results/{args.model}/checkpoint.pth",
            map_location=device,
        )["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()

    vae = ViewEncoder(backbone=args.vae).to(device)
    vae.eval()

    transform = Compose([Resize((img_size, img_size), antialias=True), ToTensor()])

    if args.dataset == "linemod":
        ref_dataset = LinemodDataset(
            "./Datasets/LINEMOD",
            image_transform=transform,
            train=True,
            selected_objects=None,
            mask_background=args.mask_background,
            use_allo=args.use_allo,
            box_margin=0.4,
        )
        query_dataset = LinemodDataset(
            "./Datasets/LINEMOD",
            image_transform=transform,
            train=False,
            selected_objects=None,
            mask_background=args.mask_background,
            use_allo=args.use_allo,
            box_margin=0.4,
        )

    elif args.dataset == "co3d":
        base_kwargs = dict(
            root_dir="./Datasets/CO3D",
            categories=[
                "ball",
                "book",
                "couch",
                "frisbee",
                "hotdog",
                "kite",
                "remote",
                "sandwich",
                "skateboard",
                "suitcase",
            ],
            split="test",
            subset="test_known",
            group_by="sequence",
            crop=True,
            crop_margin=0.2,
            image_transform=transform,
        )
        split_seed = random.randint(0, 1000)
        n_query = 10

        ref_dataset = CO3DDataset(
            **base_kwargs,
            role="ref",
            n_query=n_query,
            split_seed=split_seed,
            use_allo=args.use_allo,
            mask_background=args.mask_background,
        )
        query_dataset = CO3DDataset(
            **base_kwargs,
            role="query",
            n_query=n_query,
            split_seed=split_seed,
            use_allo=args.use_allo,
            mask_background=args.mask_background,
        )

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    print(
        f"Evaluating on {len(query_dataset.indices_dict)} {query_dataset.get_name()} objects:"
    )
    print(transform)
    print("Model used:", args.model)
    print("Encoder used:", args.vae)
    print("Number of references:", args.n_reference)

    results_list = []
    for _ in range(args.eval_times):
        rot_dict = eval_pose(
            vae,
            model,
            ref_dataset,
            query_dataset,
            args.n_reference,
            batch_size=1,
            verbose=args.verbose,
            degree=args.degree,
            fps=args.fps,
            quat=args.quat,
            in_plane_aug=args.in_plane_aug,
            n_init=args.n_init,
        )
        print(rot_dict)
        results_list.append(rot_dict)

    if args.eval_times > 1:
        averaged_results = average_results(results_list)
        print("averaged_results")
        print(averaged_results)


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)