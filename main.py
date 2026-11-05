"""
Main program script.
"""

import argparse
import os
import random
from functools import partial


import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from diffusers import AutoencoderKL
from PIL import Image
from timm.layers import Mlp
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.transforms import (
    Compose,
    Normalize,
    Resize,
    ToTensor,
)

from dataset import (
    CustomConcatDataset,
    EvalBatchSampler,
    GsoDataset,
    LinemodDataset,
    ObjectBatchSampler,
    ShapeNetDataset,
)
from utils import (
    EMA,
    encode_pose,
    in_plane_ref_aug,
    in_plane_rotation,
    random_rotate_poses,
    to_matrix,
    get_references,
    get_references_fps
)
from taesd import TAESD


def get_parser():
    parser = argparse.ArgumentParser(
        description="Train Eff-GRot for category-agnostic rotation estimation."
    )

    parser.add_argument("--exp_name", default="test", type=str)
    parser.add_argument("--output_dir", default="./ckpts", type=str)
    parser.add_argument("--img_size", default=64, type=int)

    parser.add_argument("--embed_dim", default=256, type=int)
    parser.add_argument("--depth", default=6, type=int)
    parser.add_argument("--encoder_depth", default=6, type=int)
    parser.add_argument("--encoder_heads", default=4, type=int)
    parser.add_argument("--num_heads", default=4, type=int)

    parser.add_argument("--n_objects", default=4, type=int)
    parser.add_argument("--n_reference", default=16, type=int)
    parser.add_argument("--n_query", default=30, type=int)
    parser.add_argument("--accum_step", default=1, type=int)

    parser.add_argument("--train", nargs="+")
    parser.add_argument(
        "--pretrained_weights",
        choices=["mae", "dino_small", "dinov2_small", "dinov2_base"],
        default="dino_small",
    )
    parser.add_argument(
        "--vae_backbone",
        choices=["taesd", "stable_diffusion", "dinov2", "resnet50"],
        default="stable_diffusion",
    )

    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--split_ratio", default=0.9, type=float)

    parser.add_argument("--encoder", action="store_true")
    parser.add_argument("--annealing", action="store_true")
    parser.add_argument("--rot_aug", action="store_true")
    parser.add_argument("--in_plane_rot", default=None, type=int)
    parser.add_argument("--min_rot", default=-180, type=int)
    parser.add_argument("--max_rot", default=180, type=int)
    parser.add_argument("--mask_background", action="store_true")
    parser.add_argument("--train_encoder", action="store_true")
    parser.add_argument("--random_init", action="store_true")
    parser.add_argument("--omit_eval", action="store_true")
    parser.add_argument("--concat_pose", action="store_true")
    parser.add_argument("--quat", action="store_true")
    parser.add_argument("--epochs", default=200, type=int, help="number of epochs")
    parser.add_argument("--eval_freq", default=1, type=int, help="number of epochs")

    return parser


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        attn_dropout_rate=0.0,
        proj_dropout_rate=0.0,
    ):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True,
            dropout=attn_dropout_rate,
            add_bias_kv=qkv_bias,
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.attn_dropout = nn.Dropout(attn_dropout_rate)
        self.proj_dropout = nn.Dropout(proj_dropout_rate)
        self.mlp = Mlp(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=proj_dropout_rate,
        )

    def forward(self, query, key, value):
        attn_output, attn_weights = self.cross_attn(
            self.norm1(query), self.norm1(key), self.norm1(value)
        )
        query = query + self.attn_dropout(attn_output)
        query = query + self.proj_dropout(self.mlp(self.norm2(query)))
        return query, attn_weights




class PoseTransformer(nn.Module):

    def __init__(
        self,
        embed_dim=384,
        encoder_depth=12,
        encoder_heads=16,
        depth=12,
        num_heads=16,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        num_views=2,
        pose_dim=9,
        encoder=False,
        latent_dim=256,
        scale_predictor=False,
        refinement_steps=1,
        concat_pose=False,
    ):
        super().__init__()
        # --------------------------------------------------------------------------
        self.concat_pose = concat_pose
        if self.concat_pose:
            embed_dim = 2 * embed_dim

        # MAE encoder specifics
        self.encoder = encoder
        if self.encoder:
            self.encoder_blocks = nn.ModuleList(
                [
                    TransformerBlock(
                        embed_dim, encoder_heads, mlp_ratio, qkv_bias=False
                    )
                    for i in range(encoder_depth)
                ]
            )
            self.norm = norm_layer(embed_dim)

        # --------------------------------------------------------------------------
        # MAE decoder specifics        
        self.num_views = num_views
        self.pose_dim = pose_dim
        self.refinement_steps = refinement_steps

        self.pose_embed_dim = embed_dim

        self.embed_dim = embed_dim
        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, self.pose_embed_dim // 2),
            nn.GELU(),
            nn.Linear(self.pose_embed_dim // 2, self.pose_embed_dim),
        )

        out_dim = pose_dim + 1 if scale_predictor else pose_dim
        self.pose_decoder = nn.Sequential(
            nn.Linear(self.pose_embed_dim, self.pose_embed_dim // 2),
            nn.GELU(),
            nn.Linear(self.pose_embed_dim // 2, out_dim),
        )

        self.mask_tensor = nn.Parameter(torch.zeros(1, self.pose_embed_dim))
        if latent_dim != embed_dim:
            self.embed_layer = nn.Linear(latent_dim, embed_dim)
        else:
            self.embed_layer = None

        self.decoder_blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio, qkv_bias=False)
                for _ in range(depth)
            ]
        )
        self.decoder_norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        self.initialize_weights()

    def initialize_weights(self):

        torch.nn.init.normal_(self.mask_tensor, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, ref_latents, ref_poses, query_latents, cross_attn=False):

        ref_latents = torch.flatten(ref_latents, start_dim=1)
        query_latents = torch.flatten(query_latents, start_dim=1)
        if self.embed_layer is not None:
            ref_latents = self.embed_layer(ref_latents)
            query_latents = self.embed_layer(query_latents)
        ref_pose_emb = self.pose_mlp(ref_poses)
        # add pose embedding
        ref_latents = ref_latents + ref_pose_emb

        mask_tensor = self.mask_tensor.expand(query_latents.shape[0], -1)
        masked_tokens = query_latents + mask_tensor
        masked_tokens, ref_latents = self.reshape_to_sequence(
            masked_tokens, ref_latents
        )  # [N, D] --> [O, V, D]
        # join reference and query tokens in one sequence
        x = torch.cat((masked_tokens, ref_latents), dim=1)

        for blk in self.decoder_blocks:
            x, attn_weights = blk(x, x, x)
        x = self.decoder_norm(x)

        x = x[:, : -self.num_views, :]
        x = self.pose_decoder(x)
        return x, attn_weights

    def reshape_to_sequence(self, x, ref_latents):
        """Reshape cls_latents as view sequence"""
        ref_latents = torch.reshape(
            ref_latents, (-1, self.num_views, ref_latents.shape[-1])
        )  # [N, D] --> [O, V, D]
        objects = ref_latents.shape[0]
        x = torch.reshape(x, (objects, -1, x.shape[-1]))  # [N, D] --> [O, V, D]
        return x, ref_latents


class ViewEncoder(torch.nn.Module):
    def __init__(self, backbone="taesd"):
        super(ViewEncoder, self).__init__()
        self.backbone = backbone

        if backbone == "taesd":
            self.encoder = TAESD().encoder
            self.decoder = TAESD().decoder
            self.forward_fn = self._forward_taesd
        elif backbone == "stable_diffusion":
            self.encoder = AutoencoderKL.from_pretrained(
                "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae"
            )
            self.forward_fn = self._forward_stable_diffusion
        else:
            raise ValueError("Unknown backbone")

    def _forward_taesd(self, image):
        return self.encoder(image)

    def _forward_stable_diffusion(self, image):
        latent = self.encoder.encode(image).latent_dist.mode() * 0.18215
        return latent

    @torch.no_grad()
    def forward(self, image):
        return self.forward_fn(image)

    @torch.no_grad()
    def decode(self, latent):
        if self.backbone == "taesd":
            return self.decoder(latent).clamp(0, 1)
        elif self.backbone == "stable_diffusion":
            latent = latent / 0.18215
            return self.encoder.decode(latent).sample.clamp(0, 1)




def pose_train_one_epoch(
    vae,
    model,
    dataloader,
    query_indices,
    reference_indices,
    optimizer,
    loss_fn,
    train_emas,
    print_freq,
    device,
    rot_aug=False,
    in_plane_rot=None,
    accum_step=1,
    quat=False,
    min_rot=-180,
    max_rot=180,
):
    result_dict = {}
    total_batches = len(dataloader)
    accumulation_steps = accum_step

    optimizer.zero_grad()
    for i, batch in enumerate(dataloader):
        images, poses = batch[0], batch[1]
        images = images.to(device)
        poses = poses.to(device)

        if in_plane_rot is not None:
            images, poses = in_plane_rotation(
                images, poses, angle_range=(-in_plane_rot, in_plane_rot)
            )

        if rot_aug:
            poses = random_rotate_poses(
                poses, angle_range=(min_rot, max_rot), rot_2d=None
            )

        query_images = images[query_indices]
        with torch.no_grad():
            query_latents = vae(query_images)
        query_latents = torch.flatten(query_latents, start_dim=1)
        query_poses = poses[query_indices]

        reference_images = images[reference_indices]
        with torch.no_grad():
            reference_latents = vae(reference_images)

        reference_poses = poses[reference_indices]

        encoded_reference_poses = encode_pose(reference_poses, quat=quat)
        encoded_query_poses = encode_pose(query_poses, quat=quat)

        pred_query_poses, attn_weights = model(
            reference_latents, encoded_reference_poses, query_latents
        )
        pred_query_poses = pred_query_poses.reshape(-1, pred_query_poses.shape[-1])

        loss_dict = loss_fn(pred_query_poses, encoded_query_poses)
        loss = loss_dict["loss"] / accumulation_steps
        loss.backward()

        if (i + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

            train_emas["loss"].update(loss_dict["loss"].item())
            result_dict["loss"] = train_emas["loss"].value()

            if (i + 1) % print_freq == 0 or (i + 1) == total_batches:
                print(
                    f" batch [{i + 1}/{total_batches}] loss: {train_emas['loss'].value()}"
                )

    return result_dict


@torch.no_grad()
def pose_validate(
    vae,
    model,
    dataloader,
    query_indices,
    reference_indices,
    loss_fn,
    device,
    in_plane_rot=None,
    quat=False,
):
    result_dict = {}
    total_loss = 0
    num_batches = len(dataloader)

    for batch in dataloader:
        images, poses = batch[0], batch[1]
        images = images.to(device)
        poses = poses.to(device)

        if in_plane_rot is not None:
            images, poses = in_plane_rotation(
                images, poses, angle_range=(-in_plane_rot, in_plane_rot)
            )

        if len(query_indices) + len(reference_indices) != len(images):
            batch_size = len(images)
            n_reference = dataloader.batch_sampler.n_reference
            n_query = dataloader.batch_sampler.n_query

            query_indices = (
                torch.arange(0, batch_size, n_query + n_reference).view(-1, 1)
                + torch.arange(0, n_query)
            ).view(-1)
            reference_indices = (
                torch.arange(0, batch_size, n_query + n_reference).view(-1, 1)
                + torch.arange(n_query, n_query + n_reference)
            ).view(-1)

        query_images = images[query_indices]
        query_latents = vae(query_images)
        query_latents = torch.flatten(query_latents, start_dim=1)
        query_poses = poses[query_indices]

        reference_images = images[reference_indices]
        reference_latents = vae(reference_images)
        reference_poses = poses[reference_indices]

        encoded_reference_poses = encode_pose(reference_poses, quat=quat)
        encoded_query_poses = encode_pose(query_poses, quat=quat)

        pred_query_poses, attn_weights = model(
            reference_latents, encoded_reference_poses, query_latents
        )
        pred_query_poses = pred_query_poses.reshape(-1, pred_query_poses.shape[-1])

        loss_dict = loss_fn(pred_query_poses, encoded_query_poses)
        total_loss += loss_dict["loss"].item()

    avg_loss = total_loss / num_batches
    result_dict["loss"] = avg_loss

    name = dataloader.dataset.get_name()
    print(f"{name} Val Loss: {avg_loss}")

    return result_dict





def cm_degree_metric(pose_pred, pose_target, degree=5):
    pose_target = pose_target.to(pose_pred.device)

    rotation_diffs = torch.matmul(
        pose_pred[:, :, :3], pose_target[:, :, :3].transpose(1, 2)
    )
    traces = torch.einsum("bii->b", rotation_diffs)
    traces = torch.clamp(traces, min=-1.0, max=3.0)

    angular_distances = torch.rad2deg(
        torch.acos(torch.clamp((traces - 1) / 2, -1.0, 1.0))
    )

    correct_rotations = (angular_distances < degree).sum().item()
    return correct_rotations



@torch.no_grad()
def eval_pose(
    vae,
    model,
    reference_dataset,
    query_dataset,
    n_references,
    batch_size=64,
    sample_num=None,
    device="cuda",
    verbose=False,
    degree=5,
    fps=False,
    quat=False,
    in_plane_aug=False,
    n_init=8,
    query_from_refs=False,
):
    model.to(device)
    model.eval()
    model.num_objects = 1
    if n_references != -1:
        model.num_views = n_references

    rot_dict = {}

    if isinstance(degree, (list, tuple)):
        degree_thresholds = [float(d) for d in degree]
    else:
        degree_thresholds = [float(degree)]

    multi_deg = len(degree_thresholds) > 1
    if multi_deg:
        rot_dict_multi = {d: {} for d in degree_thresholds}

    object_names = list(reference_dataset.indices_dict.keys())
    print("Evaluating:", reference_dataset.get_name())

    if sample_num is not None:
        sample_num = min(sample_num, len(reference_dataset.objects_dirs))
        random.seed(42)
        object_names = random.sample(object_names, sample_num)
        random.seed()

    for object_name in object_names:
        if verbose:
            print(f"Evaluating:{object_name}")

        total_correct_rots = 0.0

        if multi_deg:
            per_deg_totals = {
                d: {"rots": 0.0, "preds": 0.0}
                for d in degree_thresholds
            }

        total_preds = 0.0
        if not fps:
            reference_images, reference_poses, object_id = get_references(
                reference_dataset, object_name, n_references
            )
        else:
            reference_images, reference_poses, object_id = get_references_fps(
                reference_dataset, object_name, n_references, n_init=n_init
            )

        model.num_views = reference_images.shape[0]

        if in_plane_aug:
            num_angles = 5
            reference_images, reference_poses = in_plane_ref_aug(
                reference_images,
                reference_poses,
                angle_range=(-40, 40),
                num_angles=num_angles,
            )
            model.num_views = model.num_views * num_angles

        reference_images = reference_images.to(device)
        reference_poses = reference_poses.to(device)

        encoded_reference_poses = encode_pose(reference_poses, quat=quat)
        reference_latents = vae(reference_images).flatten(1)

        if query_from_refs:
            q_idx = torch.randint(0, reference_images.size(0), (1,)).item()
            query_images = reference_images[q_idx]
            query_poses = reference_poses[q_idx]

            keep = torch.ones(reference_images.size(0), dtype=torch.bool)
            keep[q_idx] = False
            reference_images = reference_images[keep]
            reference_poses = reference_poses[keep]

            model.num_views = reference_images.size(0)
            encoded_reference_poses = encode_pose(reference_poses, quat=quat)
            reference_latents = vae(reference_images).flatten(1)

            query_loader = DataLoader(
                [(query_images, query_poses, object_id[0])], batch_size=1
            )
        else:
            batch_sampler = EvalBatchSampler(query_dataset, object_name, batch_size)
            query_loader = DataLoader(
                query_dataset, batch_sampler=batch_sampler, num_workers=4
            )

        for batch in query_loader:
            query_images, query_poses, query_obj = (
                batch[0].to(device),
                batch[1].to(device),
                batch[2],
            )

            query_latents = vae(query_images)
            predictions, attn_weights = model(
                reference_latents,
                encoded_reference_poses,
                query_latents,
            )

            pred_query_poses = predictions[:, :, :6].reshape(-1, predictions.shape[-1])
            pred_query_poses = to_matrix(pred_query_poses)

            if multi_deg:
                for d in degree_thresholds:
                    crots = cm_degree_metric(pred_query_poses, query_poses, degree=d)
                    per_deg_totals[d]["rots"] += crots
                    per_deg_totals[d]["preds"] += len(pred_query_poses)
            else:
                d = degree_thresholds[0]
                crots = cm_degree_metric(pred_query_poses, query_poses, degree=d)
                total_correct_rots += crots
                total_preds += len(pred_query_poses)

        if multi_deg:
            for d in degree_thresholds:
                preds_cnt = per_deg_totals[d]["preds"] if per_deg_totals[d]["preds"] > 0 else 1.0
                rot_dict_multi[d][object_name] = per_deg_totals[d]["rots"] / preds_cnt

                if verbose:
                    print(f"Rotation Acc@{d}°:", rot_dict_multi[d][object_name])
        else:
            rot_dict[object_name] = total_correct_rots / total_preds

            if verbose:
                print(f"Rotation Acc:", rot_dict[object_name])

    if multi_deg:
        for d in degree_thresholds:
            r_vals = list(rot_dict_multi[d].values())
            rot_dict_multi[d]["average"] = (
                sum(r_vals) / len(r_vals) if len(r_vals) > 0 else 0.0
            )
            print(f"Average Rotation Acc@{d}°:", rot_dict_multi[d]["average"])
        return rot_dict_multi
    else:
        rot_dict["average"] = (
            sum(rot_dict.values()) / len(rot_dict) if len(rot_dict) > 0 else 0.0
        )
        print(f"Average Rotation Acc:", rot_dict["average"])
        return rot_dict


class L2Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predicted, target):
        loss = torch.linalg.norm(predicted - target, dim=1).mean()
        return {"loss": loss}



def get_latent_dim(img_size):
    with torch.no_grad():
        vae = TAESD(encoder_path=None, decoder_path=None)
        img = torch.rand(1, 3, img_size, img_size)
        latent = vae.encoder(img)
        latent = torch.flatten(latent, start_dim=1)
        latent_dim = latent.shape[-1]
    # Manually delete references to free memory
    del vae, img, latent
    torch.cuda.empty_cache()

    return latent_dim


def transform_keys(state_dict):
    mapping = {
        "attn.qkv.weight": "cross_attn.in_proj_weight",
        "attn.qkv.bias": "cross_attn.in_proj_bias",
        "attn.proj.weight": "cross_attn.out_proj.weight",
        "attn.proj.bias": "cross_attn.out_proj.bias",
    }
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in mapping.items():
            if old in key:
                new_key = key.replace(old, new)
        new_state_dict[new_key] = value
    return new_state_dict



class ReplaceBackgroundTransform:
    def __init__(
        self,
        background_images,
        jitter_params=(0.4, 0.4, 0.4, 0.4),
        scale=(0.5, 1.0),
        ratio=(3 / 4, 4 / 3),
    ):
        """
        Args:
            background_images (list or dataset): A list or dataset of background images.
            jitter_params (tuple): Parameters for color jitter (brightness, contrast, saturation, hue).
            scale (tuple): Range of size of the crop relative to the original size of the background image.
            ratio (tuple): Range of aspect ratio of the crop.
        """
        self.background_images = background_images
        self.color_jitter = T.ColorJitter(*jitter_params)
        self.scale = scale
        self.ratio = ratio

    def __call__(self, image):
        """
        Apply the transformation to replace the transparent background of the input RGBA image with a random background.

        Args:
            image (torch.Tensor): The input image tensor of shape (4, H, W) representing RGBA.

        Returns:
            torch.Tensor: The image with the transparent background replaced, in RGB format.
        """
        # Ensure the image has 4 channels (RGBA)
        if image.shape[0] != 4:
            raise ValueError("Input image must have 4 channels (RGBA)")

        # Separate RGB and Alpha channels
        rgb = image[:3, :, :]  # Shape: (3, H, W)
        alpha = image[3, :, :]  # Shape: (H, W)

        # Randomly select a background from the provided background images
        background = random.choice(self.background_images)


        # Use the alpha channel as a mask to blend the image with the background
        mask = alpha.unsqueeze(0).repeat(3, 1, 1)  # Shape: (3, H, W)
        replaced_rgb = rgb * mask + background * (1 - mask)

        return replaced_rgb


class ConvertToRGB:
    def __call__(self, img):
        # Check if the image has an alpha channel (RGBA)
        if img.mode == "RGBA":
            # Convert RGBA to RGB by discarding the alpha channel
            img = img.convert("RGB")
        return img


def ConvertToRGB_white(img):
    """Convert RGBA image to RGB with a white background."""
    if img.mode == "RGBA":
        # Convert image to numpy array
        arr = np.array(img)

        # Extract RGB channels and Alpha channel
        r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]

        # Create a white background where alpha is 0
        white_background = np.ones_like(arr[:, :, :3]) * 255

        # Blend the image with the white background based on alpha
        rgb_image = (
            arr[:, :, :3] * (a[:, :, None] / 255)
            + white_background * (1 - a[:, :, None] / 255)
        ).astype(np.uint8)

        # Convert back to PIL Image
        img = Image.fromarray(rgb_image, "RGB")

    return img


def load_sun397_backgrounds(root, img_size, num_backgrounds=2000, train_split=1500):
    # Any folder of SUN397 images works (original archive layout or a flat export).
    sun397_dir = os.path.join(root, "Datasets", "SUN397")
    image_paths = sorted(
        os.path.join(dirpath, file)
        for dirpath, _, files in os.walk(sun397_dir)
        for file in files
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not image_paths:
        raise FileNotFoundError(f"Couldn't find any background images in {sun397_dir}.")

    transform = Compose([Resize((img_size, img_size), antialias=True), ToTensor()])
    num_backgrounds = min(num_backgrounds, len(image_paths))
    background_paths = random.sample(image_paths, num_backgrounds)
    background_images = [
        transform(Image.open(path).convert("RGB")) for path in background_paths
    ]

    return background_images[:train_split], background_images[train_split:]


##############################################################


def main(args):
    """
    Function containing the main program script.

    Args:
        args (argparse.Namespace): Command-line arguments.f

    """
    root = "."

    img_size = (args.img_size, args.img_size)

    if not args.train:
        raise ValueError("Please provide at least one dataset name with --train")

    train_background_images, val_background_images = load_sun397_backgrounds(
    root=root,
    img_size=args.img_size,
    num_backgrounds=2000,
    train_split=1500,
)
    ReplaceBackground_train = ReplaceBackgroundTransform(train_background_images)
    ReplaceBackground_val = ReplaceBackgroundTransform(val_background_images)



    train_transform = Compose([Resize(img_size, antialias=True), ToTensor()])

    val_transform = Compose([Resize(img_size, antialias=True), ToTensor()])
    if args.vae_backbone == "stable_diffusion":
        val_transform.transforms.append(Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))

    datasets = []
    val_datasets = []


    if "shapenet" in args.train:

        shapenet_train_transform = Compose(
            [Resize(img_size, antialias=True), ToTensor(), ReplaceBackground_train]
        )
        shapenet_val_transform = Compose(
        [   Resize(img_size, antialias=True), ToTensor(), ReplaceBackground_val]
        )

        if args.vae_backbone == "stable_diffusion":
            shapenet_train_transform.transforms.append(
                Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            )
            shapenet_val_transform.transforms.append(
                Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            )

        datasets.append(
            ShapeNetDataset(
                root + "/Datasets/shapenet",
                image_transform=shapenet_train_transform,
            )
        )


        val_datasets.append(
            ShapeNetDataset(
                root + "/Datasets/shapenet_val",
                image_transform=shapenet_val_transform,
            )
        )

   

    if "gso" in args.train:
        gso_root = root + "/Datasets/google_scanned_objects"

        gso_train_transform = Compose(
            [
                Resize(img_size, antialias=True),
                ToTensor(),
                ReplaceBackground_train,
            ]
        )

        gso_val_transform = Compose(
            [
                Resize(img_size, antialias=True),
                ToTensor(),
                ReplaceBackground_val,
            ]
        )

        if args.vae_backbone == "stable_diffusion":
            gso_train_transform.transforms.append(
                Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            )
            gso_val_transform.transforms.append(
                Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            )

        datasets.append(
            GsoDataset(
                gso_root,
                image_transform=gso_train_transform,
                split_ratio=args.split_ratio,
                train=True,
                img_size=args.img_size,
            )
        )

        val_datasets.append(
            GsoDataset(
                gso_root,
                image_transform=gso_val_transform,
                split_ratio=args.split_ratio,
                train=False,
                img_size=args.img_size,
            )
        )



   
    print(val_transform)


    # Use official reference-query split for LINEMOD
    # selected_objects = "selected" if "linemod" in args.train else None
    linemod_ref = LinemodDataset(
        root + "/Datasets/LINEMOD",
        image_transform=val_transform,
        train=True,
        mask_background=args.mask_background,
        use_allo=True,
        box_margin=0.4,
    )

    linemod_query = LinemodDataset(
        root + "/Datasets/LINEMOD",
        image_transform=val_transform,
        train=False,
        mask_background=args.mask_background,
        use_allo=True,
        box_margin=0.4,
    )

    if len(datasets) > 1:
        dataset = CustomConcatDataset(datasets)
    else:
        dataset = datasets[0]

    sampler = ObjectBatchSampler

    batch_sampler = sampler(
        dataset,
        n_objects=args.n_objects,
        n_reference=args.n_reference,
        n_query=args.n_query,
        shuffle_objects=True,
        drop_last=True,
    )

    dataloader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=4)
    print("train length:", len(dataset))
    print("train objects:", len(dataset.indices_dict.keys()))

    val_dataloaders = []
    for val_dataset in val_datasets:
        name = val_dataset.get_name()
        print(f"{name} val length:", len(val_dataset))
        print(f"{name} val objects:", len(val_dataset.objects_dirs))
        val_batch_sampler = sampler(
            val_dataset,
            n_objects=args.n_objects,
            n_reference=args.n_reference,
            n_query=args.n_query,
            shuffle_objects=False,
            drop_last=False,
        )

        val_dataloaders.append(
            DataLoader(val_dataset, batch_sampler=val_batch_sampler, num_workers=4)
        )

    # Train model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_freq = 100
    train_emas = {
    "loss": EMA(),
    }
    loss_fn = L2Loss()

    lr = args.lr


    if args.encoder:
        print("Using encoder")

    n_query = args.n_query
    n_reference = args.n_reference
    n_objects = args.n_objects

    pose_dim = 4 if args.quat else 6

    if args.vae_backbone == "dinov2":
        latent_dim = 384
    elif args.vae_backbone == "resnet50":
        latent_dim = 2048
    else:
        latent_dim = get_latent_dim(args.img_size)
    embed_dim_dict = {
        "mae": 768,
        "dinov2_base": 768,
        "dino_small": 384,
        "dinov2_small": 384,
        "resnet50": 2048,
    }
    depth_dict = {
        "mae": 12,
        "dinov2_base": 12,
        "dino_small": 12,
        "dinov2_small": 12,
    }
    num_heads_dict = {
        "mae": 12,
        "dinov2_base": 12,
        "dino_small": 6,
        "dinov2_small": 6,
    }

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
        encoder_depth=args.encoder_depth,
        encoder_heads=args.encoder_heads,
        num_heads=num_heads,
        mlp_ratio=4,
        num_views=args.n_reference,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        pose_dim=pose_dim,
        encoder=args.encoder,
        latent_dim=latent_dim,
        concat_pose=args.concat_pose,
    )

    if args.random_init is not True:
        if args.pretrained_weights == "dino_small":
            print("Initialized to DINO small")
            pretrained_model_state_dict = torch.hub.load(
                "facebookresearch/dino:main", "dino_vits16"
            ).blocks.state_dict()
            transformed_state_dict = transform_keys(pretrained_model_state_dict)
            model.decoder_blocks.load_state_dict(transformed_state_dict)
        elif args.pretrained_weights == "dinov2_small":
            print("Initialized to DINOv2 small")
            pretrained_model_state_dict = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vits14"
            ).blocks.state_dict()
            transformed_state_dict = transform_keys(pretrained_model_state_dict)
            model.decoder_blocks.load_state_dict(transformed_state_dict, strict=False)
        
    print(
        "Image size:",
        args.img_size,
        "Latent dim:",
        latent_dim,
        "Embed dim:",
        embed_dim,
    )

    if args.vae_backbone == "dinov2":
        vae = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

    elif args.vae_backbone == "resnet50":
        vae = torch.hub.load("facebookresearch/dino:main", "dino_resnet50")

    else:
        vae = ViewEncoder(backbone=args.vae_backbone)

    if args.train_encoder == False:
        # Freeze VAE
        for param in vae.parameters():
            param.requires_grad = False
        vae.eval()

    vae.to(device)
    model.to(device)

    encoder_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    total_params = (
        sum(p.numel() for p in model.parameters() if p.requires_grad) + encoder_params
    )
    print("Model parameters:", f"{total_params / 1e6:.1f}", "M")

    optimizer = torch.optim.AdamW(list(model.parameters()), lr=lr, weight_decay=0.0)

    batch_size = n_objects * (n_reference + n_query)
    query_indices = (
        torch.arange(0, batch_size, n_query + n_reference).view(-1, 1)
        + torch.arange(0, n_query)
    ).view(-1)
    reference_indices = (
        torch.arange(0, batch_size, n_query + n_reference).view(-1, 1)
        + torch.arange(n_query, n_query + n_reference)
    ).view(-1)

    exp_name = args.exp_name
    epochs = args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 10)

    output_dir = args.output_dir
    exp_dir = f"{args.output_dir}/{epochs}ep_{exp_name}"
    if not os.path.exists(exp_dir):
        os.makedirs(exp_dir)


    # Check if model and training state exists to resume training
    checkpoint_path = f"{output_dir}/{epochs}ep_{exp_name}/checkpoint.pth"
    if os.path.exists(checkpoint_path):
        print("Resuming training from checkpoint")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if args.annealing:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]
        train_loss_per_epoch = checkpoint["train_loss"]
        val_loss_per_epoch = checkpoint["val_loss"]
        train_result = checkpoint["train_result"]
        val_result = checkpoint["val_result"]
        test_result = checkpoint["test_result"]
    else:
        start_epoch = 0
        train_loss_per_epoch = {"Train": {}}
        val_loss_per_epoch = {
            dataloader.dataset.get_name(): {} for dataloader in val_dataloaders
        }
        train_result = {"Train": {}}
        val_result = {
            dataloader.dataset.get_name(): {} for dataloader in val_dataloaders
        }
        test_result = {}

    for epoch in range(start_epoch, epochs):
        print(f"Epoch:{epoch + 1}/{epochs}")

        model.train()
        if args.train_encoder == True:
            vae.train()

       
        train_loss_dict = pose_train_one_epoch(
            vae,
            model,
            dataloader,
            query_indices,
            reference_indices,
            optimizer,
            loss_fn,
            train_emas,
            print_freq,
            device,
            rot_aug=args.rot_aug,
            in_plane_rot=args.in_plane_rot,
            accum_step=args.accum_step,
            quat=args.quat,
            min_rot=args.min_rot,
            max_rot=args.max_rot,
        )
        if args.annealing:
            scheduler.step()

        for key, value in train_loss_dict.items():
            train_loss_per_epoch["Train"].setdefault(key, []).append(value)

        model.eval()
        vae.eval()
        for val_dataloader in val_dataloaders:

            val_loss_dict = pose_validate(
                vae,
                model,
                val_dataloader,
                query_indices,
                reference_indices,
                loss_fn,
                device,
                in_plane_rot=args.in_plane_rot,
                quat=args.quat,
            )

            dataset_name = val_dataloader.dataset.get_name()
            for key, value in val_loss_dict.items():
                val_loss_per_epoch[dataset_name].setdefault(key, []).append(value)


        # Evaluate on subset of training and validation set on specific intervals
        if (epoch + 1) % args.eval_freq == 0 or (epoch + 1) == epochs:

            rot_dict = eval_pose(
                vae,
                model,
                dataset,
                dataset,
                n_reference,
                sample_num=50,
                degree=5,
                verbose=False,
                quat=args.quat,
            )

            train_result["Train"].setdefault("rot_acc", []).append(rot_dict["average"])

            for val_dataloader in val_dataloaders:
                val_dataset = val_dataloader.dataset
                rot_dict = eval_pose(
                vae,
                model,
                val_dataset,
                val_dataset,
                n_reference,
                sample_num=50,
                degree=5,
                verbose=False,
                quat=args.quat,
            )

            dataset_name = val_dataset.get_name()
            val_result[dataset_name].setdefault("rot_acc", []).append(rot_dict["average"])

  

            if not args.omit_eval:

                rot_dict = eval_pose(
                    vae,
                    model,
                    linemod_ref,
                    linemod_query,
                    n_reference,
                    sample_num=50,
                    degree=15,
                    quat=args.quat,
                )

                test_result.setdefault("LINEMOD_Acc15", {}).setdefault(
                    "rot_acc", []
                ).append(rot_dict["average"])



        # Save checkpoint
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": (
                    scheduler.state_dict() if args.annealing else None
                ),
                "train_loss": train_loss_per_epoch,
                "val_loss": val_loss_per_epoch,
                "train_result": train_result,
                "val_result": val_result,
                "test_result": test_result,
            },
            checkpoint_path,
        )


if __name__ == "__main__":

    parser = get_parser()
    args = parser.parse_args()
    main(args)
