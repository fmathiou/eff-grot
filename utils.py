from __future__ import annotations

import random

import numpy as np
import torch


import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF



def get_references(dataset, object_name, n_references):
    object_indices = dataset.indices_dict[object_name]
    if n_references == -1:
        sampled_indices = object_indices
    else:
        sampled_indices = random.sample(object_indices, n_references)

    images, poses, object_ids = [], [], []
    for index in sampled_indices:
        image, pose, obj_id = dataset[index]
        images.append(image)
        poses.append(pose)
        object_ids.append(obj_id)

    return torch.stack(images), torch.stack(poses), object_ids


def angular_distance(R1, R2):
    """Compute angular distance between two rotation matrices."""
    R_diff = np.dot(R1[:3, :3].T, R2[:3, :3])
    trace = np.trace(R_diff)
    value = np.clip((trace - 1) / 2, -1.0, 1.0)
    return np.arccos(value)




def farthest_point_sampling(poses, n_references, n_init=8):
    """Perform FPS on poses using rotation distance."""
    n_poses = len(poses)
    n_init = min(n_init, n_poses, n_references)

    selected_indices = random.sample(range(n_poses), n_init)
    distances = np.full(n_poses, np.inf)

    for init_idx in selected_indices:
        for i in range(n_poses):
            dist = angular_distance(poses[i], poses[init_idx])
            distances[i] = min(distances[i], dist)

    for _ in range(n_init, min(n_references, n_poses)):
        farthest_index = np.argmax(distances)
        selected_indices.append(farthest_index)

        for i in range(n_poses):
            dist = angular_distance(poses[i], poses[farthest_index])
            distances[i] = min(distances[i], dist)

    return selected_indices


def get_references_fps(dataset, object_name, n_references, n_init=8):
    object_indices = dataset.indices_dict[object_name]
    all_poses = [dataset[index][1] for index in object_indices]

    if n_references == -1 or n_references >= len(object_indices):
        sampled_indices = list(range(len(object_indices)))
    else:
        sampled_indices = farthest_point_sampling(all_poses, n_references, n_init)

    images, poses, object_ids = [], [], []
    for index in sampled_indices:
        image, pose, obj_id = dataset[object_indices[index]]
        images.append(image)
        poses.append(pose)
        object_ids.append(obj_id)

    return torch.stack(images), torch.stack(poses), object_ids




class EMA:
    """Simple exponential moving average tracker."""

    def __init__(self, beta: float = 0.1):
        self.beta = beta
        self.ema = None

    def update(self, value: float) -> None:
        if self.ema is None:
            self.ema = value
        else:
            self.ema = self.beta * value + (1.0 - self.beta) * self.ema

    def value(self):
        return self.ema


def rotation_matrix_to_6d(rotation_matrices: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to the 6D representation.

    Args:
        rotation_matrices: Tensor of shape (N, 3, 3)

    Returns:
        Tensor of shape (N, 6)
    """
    if rotation_matrices.ndim != 3 or rotation_matrices.shape[-2:] != (3, 3):
        raise ValueError("rotation_matrices must have shape (N, 3, 3)")

    first_column = rotation_matrices[:, :, 0]
    second_column = rotation_matrices[:, :, 1]
    return torch.cat((first_column, second_column), dim=1)


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to quaternions in (w, x, y, z) format.

    Args:
        R: Tensor of shape (N, 3, 3)

    Returns:
        Tensor of shape (N, 4)
    """
    if R.ndim != 3 or R.shape[-2:] != (3, 3):
        raise ValueError("Input rotation matrices must have shape (N, 3, 3).")

    n = R.shape[0]
    q = torch.zeros((n, 4), dtype=R.dtype, device=R.device)

    r11 = R[:, 0, 0]
    r12 = R[:, 0, 1]
    r13 = R[:, 0, 2]
    r21 = R[:, 1, 0]
    r22 = R[:, 1, 1]
    r23 = R[:, 1, 2]
    r31 = R[:, 2, 0]
    r32 = R[:, 2, 1]
    r33 = R[:, 2, 2]

    trace = r11 + r22 + r33

    mask_w = trace > 0.0
    mask_x = (r11 > r22) & (r11 > r33) & (~mask_w)
    mask_y = (~mask_w) & (~mask_x) & (r22 > r33)
    mask_z = (~mask_w) & (~mask_x) & (~mask_y)

    if mask_w.any():
        s = torch.sqrt(trace[mask_w] + 1.0) * 2.0
        q[mask_w, 0] = 0.25 * s
        q[mask_w, 1] = (r32[mask_w] - r23[mask_w]) / s
        q[mask_w, 2] = (r13[mask_w] - r31[mask_w]) / s
        q[mask_w, 3] = (r21[mask_w] - r12[mask_w]) / s

    if mask_x.any():
        s = torch.sqrt(1.0 + r11[mask_x] - r22[mask_x] - r33[mask_x]) * 2.0
        q[mask_x, 0] = (r32[mask_x] - r23[mask_x]) / s
        q[mask_x, 1] = 0.25 * s
        q[mask_x, 2] = (r12[mask_x] + r21[mask_x]) / s
        q[mask_x, 3] = (r13[mask_x] + r31[mask_x]) / s

    if mask_y.any():
        s = torch.sqrt(1.0 + r22[mask_y] - r11[mask_y] - r33[mask_y]) * 2.0
        q[mask_y, 0] = (r13[mask_y] - r31[mask_y]) / s
        q[mask_y, 1] = (r12[mask_y] + r21[mask_y]) / s
        q[mask_y, 2] = 0.25 * s
        q[mask_y, 3] = (r23[mask_y] + r32[mask_y]) / s

    if mask_z.any():
        s = torch.sqrt(1.0 + r33[mask_z] - r11[mask_z] - r22[mask_z]) * 2.0
        q[mask_z, 0] = (r21[mask_z] - r12[mask_z]) / s
        q[mask_z, 1] = (r13[mask_z] + r31[mask_z]) / s
        q[mask_z, 2] = (r23[mask_z] + r32[mask_z]) / s
        q[mask_z, 3] = 0.25 * s

    q = q / torch.norm(q, dim=1, keepdim=True).clamp_min(1e-8)
    return q


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternions in (w, x, y, z) format to rotation matrices.

    Args:
        q: Tensor of shape (N, 4)

    Returns:
        Tensor of shape (N, 3, 3)
    """
    if q.ndim != 2 or q.shape[-1] != 4:
        raise ValueError("Input quaternions must have shape (N, 4).")

    q = q / torch.norm(q, dim=1, keepdim=True).clamp_min(1e-8)

    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R = torch.zeros((q.shape[0], 3, 3), dtype=q.dtype, device=q.device)

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)

    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)

    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)

    return R


def encode_pose(
    poses: torch.Tensor,
    quat: bool = False,
) -> torch.Tensor:
    """
    Encode pose matrices using rotation only.

    Args:
        poses: Tensor of shape (N, 3, 4)
        quat: If True, encode rotation as quaternion, else use 6D rotation

    Returns:
        If quat=False: (N, 6)
        If quat=True:  (N, 4)
    """
    if poses.ndim != 3 or poses.shape[1:] != (3, 4):
        raise ValueError("poses must have shape (N, 3, 4)")

    rotations = poses[:, :, :3]

    if quat:
        return matrix_to_quat(rotations)
    return rotation_matrix_to_6d(rotations)


def to_matrix(d6_or_pose: torch.Tensor) -> torch.Tensor:
    """
    Convert predicted pose representation back to matrix form.

    Supported inputs:
    - (N, 6): 6D rotation representation -> (N, 3, 3)
    - (N, 4): quaternion -> (N, 3, 3)
    - (N, 9): 6D rotation + translation -> (N, 3, 4)
    - (N, 7): quaternion + translation -> (N, 3, 4)

    Returns:
        Rotation matrices or full pose matrices.
    """
    last_dim = d6_or_pose.size(-1)

    if last_dim == 6:
        a1 = d6_or_pose[..., :3]
        a2 = d6_or_pose[..., 3:6]

        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)

        return torch.stack([b1, b2, b3], dim=2)

    if last_dim == 4:
        return quat_to_matrix(d6_or_pose)

    if last_dim == 9:
        rotation = to_matrix(d6_or_pose[..., :6])
        translation = d6_or_pose[..., 6:].unsqueeze(-1)
        return torch.cat((rotation, translation), dim=-1)

    if last_dim == 7:
        rotation = quat_to_matrix(d6_or_pose[..., :4])
        translation = d6_or_pose[..., 4:].unsqueeze(-1)
        return torch.cat((rotation, translation), dim=-1)

    raise ValueError("Input tensor must have last dimension 4, 6, 7, or 9.")


def _build_z_rotation_matrices(angles_rad: torch.Tensor) -> torch.Tensor:
    """
    Build batched Z-axis rotation matrices.

    Args:
        angles_rad: Tensor of shape (B,)

    Returns:
        Tensor of shape (B, 3, 3)
    """
    c = torch.cos(angles_rad)
    s = torch.sin(angles_rad)

    return torch.stack(
        [
            c,
            s,
            torch.zeros_like(c),
            -s,
            c,
            torch.zeros_like(c),
            torch.zeros_like(c),
            torch.zeros_like(c),
            torch.ones_like(c),
        ],
        dim=-1,
    ).view(-1, 3, 3)


def in_plane_rotation(
    images: torch.Tensor,
    poses: torch.Tensor,
    angle_range=(-20, 20),
    padding: int = 20,
    pad_mode: str = "edge",
):
    """
    Apply random in-plane image rotation and update poses accordingly.

    Args:
        images: Tensor of shape (B, C, H, W)
        poses: Tensor of shape (B, 3, 4)
        angle_range: (min_deg, max_deg)
        padding: padding before rotate/crop
        pad_mode: padding mode for torchvision pad

    Returns:
        rotated_images: Tensor of shape (B, C, H, W)
        rotated_poses: Tensor of shape (B, 3, 4)
    """
    if images.ndim != 4:
        raise ValueError("images must have shape (B, C, H, W)")
    if poses.ndim != 3 or poses.shape[1:] != (3, 4):
        raise ValueError("poses must have shape (B, 3, 4)")

    batch_size = images.shape[0]
    device = images.device
    h, w = images.shape[2:]

    angles = (
        torch.rand(batch_size, device=device) * (angle_range[1] - angle_range[0])
        + angle_range[0]
    )
    angles_rad = torch.deg2rad(angles)

    Rz = _build_z_rotation_matrices(angles_rad)

    rotations = poses[:, :, :3]
    translations = poses[:, :, 3:]
    rotated_rotations = torch.bmm(Rz, rotations)
    rotated_poses = torch.cat([rotated_rotations, translations], dim=-1)

    padded_images = torch.stack(
        [
            TF.pad(img, (padding, padding, padding, padding), padding_mode=pad_mode)
            for img in images
        ]
    )

    rotated_padded_images = torch.stack(
        [TF.rotate(img, angle.item()) for img, angle in zip(padded_images, angles)]
    )

    rotated_images = rotated_padded_images[
        :, :, padding : padding + h, padding : padding + w
    ]

    return rotated_images, rotated_poses


def in_plane_ref_aug(
    images: torch.Tensor,
    poses: torch.Tensor,
    angle_range=(-90, 90),
    num_angles: int = 5,
    padding: int = 20,
    pad_mode: str = "edge",
):
    """
    Augment reference views by rotating each image with fixed in-plane angles.

    Args:
        images: Tensor of shape (B, C, H, W)
        poses: Tensor of shape (B, 3, 4)
        angle_range: (min_deg, max_deg)
        num_angles: number of equally spaced angles
        padding: padding before rotate/crop
        pad_mode: padding mode for torchvision pad

    Returns:
        aug_images: Tensor of shape (B * num_angles, C, H, W)
        aug_poses: Tensor of shape (B * num_angles, 3, 4)
    """
    if images.ndim != 4:
        raise ValueError("images must have shape (B, C, H, W)")
    if poses.ndim != 3 or poses.shape[1:] != (3, 4):
        raise ValueError("poses must have shape (B, 3, 4)")

    device = images.device
    batch_size = images.shape[0]
    h, w = images.shape[2:]

    angles_deg = torch.linspace(
        angle_range[0], angle_range[1], steps=num_angles, device=device
    )

    padded_images = torch.stack(
        [
            TF.pad(img, (padding, padding, padding, padding), padding_mode=pad_mode)
            for img in images
        ]
    )

    all_rotated_images = []
    all_rotated_poses = []

    rotations = poses[:, :, :3]
    translations = poses[:, :, 3:]

    for angle_deg in angles_deg:
        angle_rad = torch.deg2rad(angle_deg).expand(batch_size)
        Rz = _build_z_rotation_matrices(angle_rad)

        rotated_rotations = torch.bmm(Rz, rotations)
        rotated_poses = torch.cat([rotated_rotations, translations], dim=-1)

        rotated_padded = torch.stack(
            [TF.rotate(padded_images[i], angle_deg.item()) for i in range(batch_size)],
            dim=0,
        )
        cropped = rotated_padded[:, :, padding : padding + h, padding : padding + w]

        all_rotated_images.append(cropped)
        all_rotated_poses.append(rotated_poses)

    return torch.cat(all_rotated_images, dim=0), torch.cat(all_rotated_poses, dim=0)


def random_rotate_poses(
    poses: torch.Tensor,
    angle_range=(30, 90),
    angles: torch.Tensor | None = None,
    rot_2d: str | None = None,
) -> torch.Tensor:
    """
    Randomly rotate a batch of poses with Euler-angle rotations.

    Args:
        poses: Tensor of shape (B, 3, 4)
        angle_range: (min_deg, max_deg)
        angles: optional tensor of shape (1, 3) or (B, 3) in degrees
        rot_2d: optional subset of axes: 'x', 'y', 'z', 'xy', 'xz', 'yz'

    Returns:
        Tensor of shape (B, 3, 4)
    """
    if poses.ndim != 3 or poses.shape[1:] != (3, 4):
        raise ValueError("poses must have shape (B, 3, 4)")

    batch_size = poses.shape[0]
    device = poses.device

    if angles is None:
        angles = (
            torch.rand(1, 3, device=device) * (angle_range[1] - angle_range[0])
            + angle_range[0]
        )

    if angles.shape[0] == 1:
        angles = angles.expand(batch_size, 3)
    elif angles.shape[0] != batch_size:
        raise ValueError("angles must have shape (1, 3) or (B, 3)")

    angles = torch.deg2rad(angles)

    c = torch.cos(angles)
    s = torch.sin(angles)

    Rx = torch.stack(
        [
            torch.ones_like(c[:, 0]),
            torch.zeros_like(c[:, 0]),
            torch.zeros_like(c[:, 0]),
            torch.zeros_like(c[:, 0]),
            c[:, 0],
            -s[:, 0],
            torch.zeros_like(c[:, 0]),
            s[:, 0],
            c[:, 0],
        ],
        dim=-1,
    ).view(batch_size, 3, 3)

    Ry = torch.stack(
        [
            c[:, 1],
            torch.zeros_like(c[:, 1]),
            s[:, 1],
            torch.zeros_like(c[:, 1]),
            torch.ones_like(c[:, 1]),
            torch.zeros_like(c[:, 1]),
            -s[:, 1],
            torch.zeros_like(c[:, 1]),
            c[:, 1],
        ],
        dim=-1,
    ).view(batch_size, 3, 3)

    Rz = torch.stack(
        [
            c[:, 2],
            -s[:, 2],
            torch.zeros_like(c[:, 2]),
            s[:, 2],
            c[:, 2],
            torch.zeros_like(c[:, 2]),
            torch.zeros_like(c[:, 2]),
            torch.zeros_like(c[:, 2]),
            torch.ones_like(c[:, 2]),
        ],
        dim=-1,
    ).view(batch_size, 3, 3)

    if rot_2d is None:
        R = torch.bmm(Rz, torch.bmm(Ry, Rx))
    elif rot_2d == "x":
        R = Rx
    elif rot_2d == "y":
        R = Ry
    elif rot_2d == "z":
        R = Rz
    elif rot_2d == "xy":
        R = torch.bmm(Ry, Rx)
    elif rot_2d == "xz":
        R = torch.bmm(Rz, Rx)
    elif rot_2d == "yz":
        R = torch.bmm(Rz, Ry)
    else:
        raise ValueError(f"Unsupported rot_2d mode: {rot_2d}")

    rotations = poses[:, :, :3]
    translations = poses[:, :, 3:]

    rotated_rotations = torch.bmm(rotations, R)
    return torch.cat([rotated_rotations, translations], dim=-1)