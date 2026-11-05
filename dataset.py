import gzip
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, Sampler


class CustomConcatDataset(ConcatDataset):
    def __init__(self, datasets):
        super().__init__(datasets)
        self.objects_dirs = {}
        self.samples = []

        for dataset in datasets:
            self.objects_dirs.update(dataset.objects_dirs)
            self.samples.extend(dataset.samples)

        self.object_to_idx = {
            obj_name: i for i, obj_name in enumerate(self.objects_dirs)
        }

        self.indices_dict = {}
        for i, sample in enumerate(self.samples):
            self.indices_dict.setdefault(sample[2], []).append(i)

    def __len__(self):
        return len(self.samples)

    def get_name(self):
        return "ConcatDataset"


class CustomDataset(Dataset):
    def __init__(
        self,
        root_dir,
        image_transform=None,
        pose_transform=None,
        split_ratio=None,
        train=None,
        seed=42,
        eval=None,
        img_size=0,
        name=None,
        rotate_img=None,
    ):
        self.root_dir = root_dir
        self.name = name
        self.rotate_img = rotate_img
        self.img_size = img_size
        self.image_transform = image_transform
        self.pose_transform = pose_transform

        self.objects_dirs = self.find_objects(root_dir)
        self.object_to_idx = {
            obj_name: i for i, obj_name in enumerate(self.objects_dirs)
        }

        if split_ratio is not None:
            objects = list(self.objects_dirs.items())
            random.seed(seed)
            random.shuffle(objects)
            random.seed()

            split_index = int(len(objects) * split_ratio)
            if train is True:
                self.objects_dirs = dict(sorted(objects[:split_index]))
            else:
                self.objects_dirs = dict(sorted(objects[split_index:]))

        self.samples = self.get_instances(self.objects_dirs)

        if eval is not None:
            random.seed(seed)
            if eval == "ref":
                self.samples = random.sample(self.samples, int(len(self.samples) * 0.2))
            elif eval == "query":
                self.samples = random.sample(self.samples, int(len(self.samples) * 0.8))
            else:
                raise NotImplementedError("Value of eval not recognised!")
            random.seed()

        self.indices_dict = {}
        for i, sample in enumerate(self.samples):
            self.indices_dict.setdefault(sample[2], []).append(i)

    def __len__(self):
        return len(self.samples)

    def find_objects(self, root_dir):
        raise NotImplementedError

    def get_instances(self, objects_dirs):
        raise NotImplementedError


class GsoDataset(CustomDataset):
    def find_objects(self, root_dir):
        with open("./assets/gso_sym_name.txt") as f:
            excluded_objects = [line.strip() for line in f.readlines()]
        with open("./assets/gso_sym_id.txt") as f:
            excluded_objects += [line.strip() for line in f.readlines()]

        objects = sorted(
            (object_name, f"{root_dir}/{object_name}")
            for object_name in os.listdir(root_dir)
            if object_name not in excluded_objects
        )

        self.cad_paths = dict(
            sorted(
                (object_name, f"{root_dir}/{object_name}/object_vert.pkl")
                for object_name in os.listdir(root_dir)
            )
        )

        if not objects:
            raise FileNotFoundError(f"Couldn't find any objects in {root_dir}.")

        return dict(objects)

    def get_instances(self, objects_dirs):
        instances = []
        for obj_name, obj_dir in objects_dirs.items():
            if os.path.exists(f"{obj_dir}/rgba_128") and self.img_size <= 128:
                image_dir = f"{obj_dir}/rgba_128"
            else:
                image_dir = f"{obj_dir}/rgb"

            pose_dir = f"{obj_dir}/pose"
            image_files = os.listdir(image_dir)
            pose_files = os.listdir(pose_dir)

            for image_file, pose_file in zip(sorted(image_files), sorted(pose_files)):
                image_path = f"{image_dir}/{image_file}"
                pose_path = f"{pose_dir}/{pose_file}"
                instances.append((image_path, pose_path, obj_name))

        return instances

    def __getitem__(self, idx):
        image_path, pose_path, obj_name = self.samples[idx]

        if "/rgb/" in image_path:
            image = rgba_from_rgb_and_mask(
                image_path, size=128 if self.img_size <= 128 else None
            )
        else:
            image = Image.open(image_path)
        pose = torch.tensor(np.loadtxt(pose_path).reshape(4, 4), dtype=torch.float32)
        pose = gso_org_transform(pose[:3, :])

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.pose_transform is not None:
            pose = self.pose_transform(pose)

        return image, pose, self.object_to_idx[obj_name]

    def get_name(self):
        return "GSO" if self.name is None else self.name


class ShapeNetDataset(CustomDataset):
    def find_objects(self, root_dir):
        objects_dirs = {}
        cad_paths = {}

        shapenet_excluded_classes = [
            "02747177",
            "02876657",
            "02880940",
            "02808440",
            "04225987",
        ]

        with open("./assets/shapenet_sym_objects.txt") as f:
            excluded_objects = [line.strip().split("/")[1] for line in f.readlines()]

        for cls in os.listdir(root_dir):
            if cls in shapenet_excluded_classes:
                continue

            cls_dir = f"{root_dir}/{cls}"
            for obj in os.listdir(cls_dir):
                if obj in excluded_objects:
                    continue

                object_dir = f"{cls_dir}/{obj}"
                objects_dirs[obj] = object_dir

                cad_dir = object_dir.split("/")
                cad_dir[2] = "ShapeNetCore"
                cad_dir = "/".join(cad_dir)
                cad_paths[obj] = cad_dir + "/models/model_normalized.obj"

        objects_dirs = dict(sorted(objects_dirs.items()))
        self.cad_paths = dict(sorted(cad_paths.items()))

        if not objects_dirs:
            raise FileNotFoundError(f"Couldn't find any objects in {root_dir}.")

        return objects_dirs

    def get_instances(self, objects_dirs):
        instances = []
        for obj_name, obj_dir in objects_dirs.items():
            image_files = [
                file
                for file in os.listdir(obj_dir)
                if os.path.splitext(file)[-1] != ".pkl"
            ]
            pose_files = [
                file
                for file in os.listdir(obj_dir)
                if os.path.splitext(file)[-1] == ".pkl"
            ]

            for image_file, pose_file in zip(sorted(image_files), sorted(pose_files)):
                image_path = f"{obj_dir}/{image_file}"
                pose_path = f"{obj_dir}/{pose_file}"
                instances.append((image_path, pose_path, obj_name))

        return instances

    def __getitem__(self, idx):
        image_path, pose_path, obj_name = self.samples[idx]

        image = Image.open(image_path)
        pose = torch.tensor(
            np.load(pose_path, allow_pickle=True)[0], dtype=torch.float32
        )

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.pose_transform is not None:
            pose = self.pose_transform(pose)

        return image, pose, self.object_to_idx[obj_name]

    def get_name(self):
        return "ShapeNet"


def rgba_from_rgb_and_mask(image_path, size=None):
    """Build an RGBA image with the object mask as alpha from the GSO renders.

    With size=128 this reproduces the cached rgba_128 images exactly.
    """
    image = Image.open(image_path).convert("RGBA")
    mask = Image.open(image_path.replace("/rgb/", "/mask/")).convert("L")
    if size is not None:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        mask = mask.resize((size, size), Image.Resampling.LANCZOS)
    image.putalpha(mask)
    return image


def gso_org_transform(pose_matrix):
    rab = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.float32)

    r_inv = pose_matrix[:, :3].clone().T
    tr = pose_matrix[:, 3].clone()
    t_inv = -r_inv @ tr
    transformed_rm2c = r_inv @ rab

    transformed_pose = torch.cat((transformed_rm2c, t_inv.unsqueeze(1)), dim=1)
    return transformed_pose


class LinemodDataset(CustomDataset):
    def __init__(
        self,
        root_dir,
        image_transform=None,
        pose_transform=None,
        train=True,
        selected_objects=None,
        mask_background=False,
        use_allo=False,
        norm_imgs=False,
        vary_scale=False,
        box_margin=None,
    ):
        self.lm_to_yolo = {
            "ape": "0801-lm1-others",
            "benchvise": "0802-lm2-others",
            "cam": "0804-lm4-others",
            "can": "0805-lm5-others",
            "cat": "0806-lm6-others",
            "driller": "0808-lm8-others",
            "duck": "0809-lm9-others",
            "eggbox": "0810-lm10-others",
            "glue": "0811-lm11-others",
            "holepuncher": "0812-lm12-others",
            "iron": "0813-lm13-others",
            "lamp": "0814-lm14-others",
            "phone": "0815-lm15-others",
        }

        self.root_dir = root_dir
        self.train = train
        self.image_transform = image_transform
        self.pose_transform = pose_transform
        self.selected_objects = selected_objects
        self.objects_dirs, self.cad_paths = self.find_objects(root_dir)
        self.mask_background = mask_background
        self.use_allo = use_allo
        self.norm_imgs = norm_imgs
        self.vary_scale = vary_scale
        self.scale_factor = 1.0
        self.box_margin = box_margin

        self.object_to_idx = {
            obj_name: i for i, obj_name in enumerate(self.objects_dirs)
        }
        self.samples = self.get_instances(self.objects_dirs, train)

        self.object_diameters = {}
        self.object_size = {}

        self.indices_dict = {}
        for i, sample in enumerate(self.samples):
            self.indices_dict.setdefault(sample[2], []).append(i)

        self.K = torch.tensor(
            [[572.4114, 0, 325.2611], [0, 573.57043, 242.04899], [0, 0, 1]],
            dtype=torch.float32,
        )

        for obj_name, obj_dir in self.objects_dirs.items():
            diameter_file = obj_dir + "/distance.txt"
            with open(diameter_file, "r") as f:
                diameter = torch.tensor([float(f.read())], dtype=torch.float32) / 100
            self.object_diameters[obj_name] = diameter

            bbox_3d = np.loadtxt(obj_dir + "/corners.txt")
            distances = np.sqrt(
                np.sum(
                    (bbox_3d[:, np.newaxis, :] - bbox_3d[np.newaxis, :, :]) ** 2,
                    axis=-1,
                )
            )
            self.object_size[obj_name] = np.max(distances)

    def find_objects(self, root_dir):
        if self.selected_objects == "train":
            with open("./assets/linemod_train.txt") as f:
                train_objects = [line.strip() for line in f.readlines()]
            objects = sorted(
                (object_name, f"{root_dir}/{object_name}")
                for object_name in os.listdir(root_dir)
                if object_name in train_objects
            )
        elif self.selected_objects == "test":
            with open("./assets/linemod_train.txt") as f:
                train_objects = [line.strip() for line in f.readlines()]
            objects = sorted(
                (object_name, f"{root_dir}/{object_name}")
                for object_name in os.listdir(root_dir)
                if object_name not in train_objects
            )
        elif self.selected_objects == "selected":
            with open("./assets/linemod_selected.txt") as f:
                selected_objects = [line.strip() for line in f.readlines()]
            objects = sorted(
                (object_name, f"{root_dir}/{object_name}")
                for object_name in os.listdir(root_dir)
                if object_name in selected_objects
            )
        else:
            objects = sorted(
                (object_name, f"{root_dir}/{object_name}")
                for object_name in os.listdir(root_dir)
                if object_name
            )

        cad_paths = sorted(
            (object_name, f"{root_dir}/{object_name}/{object_name}.pkl")
            for object_name in os.listdir(root_dir)
        )

        if not objects:
            raise FileNotFoundError(f"Couldn't find any objects in {root_dir}.")

        return dict(objects), dict(cad_paths)

    def get_instances(self, objects_dirs, train):
        detections_dict = None if train is True or train is None else get_yolo_detections()

        instances = []
        for obj_name, obj_dir in objects_dirs.items():
            pose_dir = f"{obj_dir}/pose"

            if train is True:
                with open(f"{obj_dir}/train.txt") as f:
                    image_paths = [line.strip() for line in f.readlines()]
            elif train is False:
                with open(f"{obj_dir}/test.txt") as f:
                    image_paths = [line.strip() for line in f.readlines()]
            else:
                with open(f"{obj_dir}/train.txt") as f:
                    train_paths = [line.strip() for line in f.readlines()]
                with open(f"{obj_dir}/test.txt") as f:
                    test_paths = [line.strip() for line in f.readlines()]
                image_paths = train_paths + test_paths

            image_numbers = [int(re.split(r"[/.]", f)[3]) for f in image_paths]
            pose_files = [
                file
                for file in os.listdir(pose_dir)
                if int(file.split(".")[0][4:]) in image_numbers
            ]
            sorted_poses = sorted(
                pose_files, key=lambda x: int(re.findall(r"\d+", x)[0])
            )

            detections_paths = (
                detections_dict[self.lm_to_yolo[obj_name]]
                if detections_dict
                else [None] * len(sorted_poses)
            )

            for image_path, pose_file, detection_path in zip(
                sorted(image_paths), sorted_poses, detections_paths
            ):
                image_path = f"Datasets/{image_path}"
                pose_path = f"{pose_dir}/{pose_file}"
                instances.append((image_path, pose_path, obj_name, detection_path))

        return instances

    def __getitem__(self, idx):
        image_path, pose_path, obj_name, detection_path = self.samples[idx]

        image = Image.open(image_path)
        pose = torch.tensor(np.load(pose_path), dtype=torch.float32)

        if self.train is False:
            if not self.norm_imgs:
                with open(detection_path, "r") as f:
                    contents = f.readlines()
                parsed_data = [parse_yolo_line(line) for line in contents][0]
                bbox = parsed_data[1:-1]
                yolo_bbox = yolo_to_crop_coordinates(bbox, image.size[0], image.size[1])
            else:
                focal_length = 573.0
                tz = pose[2, 3]
                ty = pose[1, 3]
                tx = pose[0, 3]
                fx = self.K[0, 0]
                fy = self.K[1, 1]
                cx = self.K[0, 2]
                cy = self.K[1, 2]

                image = np.array(image)
                crop_size = (
                    self.scale_factor
                    * self.object_diameters[obj_name]
                    * focal_length
                    / tz
                )
                object_center = (tx * fx / tz + cx, ty * fy / tz + cy)

                if self.vary_scale:
                    crop_scale = random.uniform(0.7, 1.0)
                    crop_size = crop_size * crop_scale

        if self.train is True or self.train is None:
            mask_num = image_path.split("/")[-1].split(".")[0][2:]
            path_parts = image_path.split("/")
            path_parts[-2], path_parts[-1] = "mask", mask_num + ".png"
            mask_path = "/".join(path_parts)

            mask = np.array(Image.open(mask_path))
            image = np.array(image)

            if self.mask_background:
                image[mask == 0] = 255

            image, _ = crop_image_square(image, mask, margin=self.box_margin)
            image = Image.fromarray(image)
        else:
            mask_num = image_path.split("/")[-1].split(".")[0][2:]
            path_parts = image_path.split("/")
            path_parts[-2], path_parts[-1] = "mask", mask_num + ".png"
            mask_path = "/".join(path_parts)

            mask = np.array(Image.open(mask_path))
            image = np.array(image)

            if self.mask_background:
                image[mask == 0] = 255

            if not self.norm_imgs:
                image = Image.fromarray(image)
                if self.box_margin is not None:
                    yolo_bbox = adjust_bbox(*yolo_bbox, margin=self.box_margin)
                image = image.crop(yolo_bbox)
            else:
                image = crop_ref(image, object_center, crop_size)

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.pose_transform is not None:
            pose = self.pose_transform(pose)

        if self.use_allo:
            pose = egocentric_to_allocentric(pose)

        if self.vary_scale:
            return image, pose, self.object_to_idx[obj_name], crop_scale
        return image, pose, self.object_to_idx[obj_name]

    def get_name(self):
        return "LINEMOD"


def crop_ref(image, object_center, crop_size):
    image_pil = Image.fromarray(image)

    width, height = image_pil.size
    x_center, y_center = object_center
    crop_size = int(crop_size)

    left = max(int(x_center - crop_size / 2), 0)
    upper = max(int(y_center - crop_size / 2), 0)
    right = min(left + crop_size, width)
    lower = min(upper + crop_size, height)

    cropped_image = image_pil.crop((left, upper, right, lower))

    if cropped_image.size != (crop_size, crop_size):
        cropped_image = cropped_image.resize((crop_size, crop_size))

    return cropped_image


def axis_angle_to_rotation_matrix(axis, angle):
    axis = axis / torch.norm(axis)
    x, y, z = axis
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)

    return torch.tensor(
        [
            [
                cos_angle + x * x * (1 - cos_angle),
                x * y * (1 - cos_angle) - z * sin_angle,
                x * z * (1 - cos_angle) + y * sin_angle,
            ],
            [
                y * x * (1 - cos_angle) + z * sin_angle,
                cos_angle + y * y * (1 - cos_angle),
                y * z * (1 - cos_angle) - x * sin_angle,
            ],
            [
                z * x * (1 - cos_angle) - y * sin_angle,
                z * y * (1 - cos_angle) + x * sin_angle,
                cos_angle + z * z * (1 - cos_angle),
            ],
        ],
        dtype=axis.dtype,
        device=axis.device,
    )


def egocentric_to_allocentric(ego_pose, cam_ray=(0, 0, 1.0)):
    if not isinstance(cam_ray, torch.Tensor):
        cam_ray = torch.tensor(cam_ray, dtype=ego_pose.dtype, device=ego_pose.device)

    trans = ego_pose[:3, 3].clone().detach()
    obj_ray = trans / torch.norm(trans)

    dot_product = torch.clamp(torch.dot(cam_ray, obj_ray), -1.0, 1.0)
    angle = math.acos(dot_product.item())

    if angle > 1e-8:
        axis = torch.linalg.cross(cam_ray, obj_ray)
        axis_norm = torch.norm(axis)
        if axis_norm > 1e-8:
            axis = axis / axis_norm
        else:
            axis = torch.tensor([0.0, 0.0, 1.0], dtype=ego_pose.dtype, device=ego_pose.device)

        rot_mat = axis_angle_to_rotation_matrix(axis, -angle)

        allo_pose = torch.zeros((3, 4), dtype=ego_pose.dtype, device=ego_pose.device)
        allo_pose[:3, 3] = trans
        allo_pose[:3, :3] = torch.mm(rot_mat, ego_pose[:3, :3])
    else:
        allo_pose = ego_pose.clone()

    return allo_pose


def get_yolo_detections(base_dir="assets/yolo_detection"):
    file_paths_dict = {}

    for root, dirs, _ in os.walk(base_dir):
        if "labels" in dirs:
            paths = []
            labels_dir = os.path.join(root, "labels")
            for file in os.listdir(labels_dir):
                if file.endswith(".txt"):
                    paths.append(os.path.join(labels_dir, file))

            if paths:
                dir_name = os.path.basename(root)
                file_paths_dict[dir_name] = sorted(
                    paths, key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
                )

    return dict(sorted(file_paths_dict.items(), key=lambda x: int(x[0][:4])))


def parse_yolo_line(line):
    values = line.split()
    class_id = int(values[0])
    x_center = float(values[1])
    y_center = float(values[2])
    width = float(values[3])
    height = float(values[4])
    confidence = float(values[5])
    return [class_id, x_center, y_center, width, height, confidence]


def yolo_to_crop_coordinates(normalized_bbox, img_width, img_height):
    x_center, y_center, bbox_width, bbox_height = normalized_bbox

    x_center_pixel = x_center * img_width
    y_center_pixel = y_center * img_height
    bbox_width_pixel = bbox_width * img_width
    bbox_height_pixel = bbox_height * img_height

    x_min = int(x_center_pixel - bbox_width_pixel / 2)
    y_min = int(y_center_pixel - bbox_height_pixel / 2)
    x_max = int(x_center_pixel + bbox_width_pixel / 2)
    y_max = int(y_center_pixel + bbox_height_pixel / 2)

    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(img_width, x_max)
    y_max = min(img_height, y_max)

    x_min, y_min, x_max, y_max = make_square_bbox(x_min, y_min, x_max, y_max)
    return x_min, y_min, x_max, y_max


def adjust_bbox(x_min, y_min, x_max, y_max, margin=0.1):
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    width = x_max - x_min
    height = y_max - y_min
    side_length = max(width, height)
    new_side_length = side_length * (1 + margin)

    x_min_new = int(round(center_x - new_side_length / 2))
    y_min_new = int(round(center_y - new_side_length / 2))
    x_max_new = int(round(center_x + new_side_length / 2))
    y_max_new = int(round(center_y + new_side_length / 2))

    return x_min_new, y_min_new, x_max_new, y_max_new


def make_square_bbox(x_min, y_min, x_max, y_max):
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    width = x_max - x_min
    height = y_max - y_min
    side_length = max(width, height)

    x_min_new = int(round(center_x - side_length / 2))
    y_min_new = int(round(center_y - side_length / 2))
    x_max_new = int(round(center_x + side_length / 2))
    y_max_new = int(round(center_y + side_length / 2))

    return x_min_new, y_min_new, x_max_new, y_max_new


def crop_image_square(image, mask, margin=None):
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    min_row, max_row = np.where(rows)[0][[0, -1]]
    min_col, max_col = np.where(cols)[0][[0, -1]]

    width = max_col - min_col
    height = max_row - min_row

    max_side = max(width, height)
    center_row = (min_row + max_row) // 2
    center_col = (min_col + max_col) // 2
    half_side = max_side // 2

    min_row = max(0, center_row - half_side)
    max_row = min(mask.shape[0] - 1, center_row + half_side)
    min_col = max(0, center_col - half_side)
    max_col = min(mask.shape[1] - 1, center_col + half_side)

    if margin is not None:
        min_col, min_row, max_col, max_row = adjust_bbox(
            min_col, min_row, max_col, max_row, margin=margin
        )

    bbox_coords = (min_col, min_row, max_col, max_row)
    cropped_image = image[min_row : max_row + 1, min_col : max_col + 1]

    return cropped_image, bbox_coords


def load_jgz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def cam2world_to_world2cam(R, T):
    R = np.asarray(R, np.float32)
    T = np.asarray(T, np.float32).reshape(3, 1)
    Rwc = R.T
    twc = -Rwc @ T
    return np.hstack([Rwc, twc])


def square_bbox_from_mask(mask, margin=0.15):
    ys, xs = np.where(mask)
    if xs.size == 0:
        h, w = mask.shape
        return 0, 0, w, h

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    side = max(x1 - x0 + 1, y1 - y0 + 1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    pad = int(round(side * margin))
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


class CO3DDataset(Dataset):
    VALID_SUBSETS = {
        "train_known",
        "train_novel",
        "val_known",
        "val_novel",
        "test_known",
        "test_novel",
    }

    def __init__(
        self,
        root_dir,
        categories=None,
        *,
        split="train",
        subset=None,
        group_by="instance",
        sequence_mode="all",
        role="all",
        n_query=0,
        split_seed=0,
        avoid_neighbors=False,
        min_mask_mass=0,
        crop=False,
        crop_margin=0.15,
        crop_resize=None,
        image_transform=None,
        pose_transform=None,
        use_allo=False,
        mask_background=False,
    ):
        super().__init__()

        assert group_by in {"sequence", "instance", "category"}
        assert sequence_mode in {"all", "ref", "query"}
        assert role in {"ref", "query", "all"}

        if subset and subset not in self.VALID_SUBSETS:
            raise ValueError(f"subset must be one of {sorted(self.VALID_SUBSETS)}")

        self.root_dir = root_dir
        self.categories = self._discover_categories(root_dir, categories)
        self.group_by = group_by
        self.sequence_mode = sequence_mode
        self.subset = subset
        self.min_mask_mass = min_mask_mass
        self.crop = crop
        self.crop_margin = crop_margin
        self.crop_resize = crop_resize
        self.image_transform = image_transform
        self.pose_transform = pose_transform
        self.role = role
        self.n_query = n_query
        self.split_seed = split_seed
        self.avoid_neighbors = avoid_neighbors
        self.use_allo = use_allo
        self.mask_background = mask_background

        self.allowed_frames = self._load_subset_lists()

        samples, ann_cache, object_to_idx = self._collect_samples(split)

        if role in {"ref", "query"} and n_query > 0:
            ref_idxs, query_idxs = self._make_ref_query_split(
                object_to_idx, samples, split_seed, n_query, avoid_neighbors
            )
            keep = ref_idxs if role == "ref" else query_idxs
            samples = [samples[i] for i in keep]
            ann_cache = [ann_cache[i] for i in keep]

            object_to_idx = {
                k: i for i, k in enumerate(sorted(set(s[2] for s in samples)))
            }

        self.samples = samples
        self._ann_cache = ann_cache
        self.object_to_idx = object_to_idx
        self.indices_dict = defaultdict(list)

        for i, (_, _, k) in enumerate(samples):
            self.indices_dict[k].append(i)

    @staticmethod
    def _discover_categories(root, cats):
        if cats is not None:
            return sorted(cats)
        return sorted(
            d
            for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")
        )

    def _load_subset_lists(self):
        if not self.subset:
            return set()

        allowed = set()
        for cat in self.categories:
            f = os.path.join(self.root_dir, cat, "set_lists.json")
            if not os.path.isfile(f):
                continue
            with open(f) as fp:
                sets = json.load(fp)
            for seq, fn, _ in sets.get(self.subset, []):
                allowed.add((seq, fn))
        return allowed

    def _make_obj_key(self, seq_name, cat):
        if self.group_by == "sequence":
            return seq_name
        if self.group_by == "instance":
            return "_".join(seq_name.split("_")[:2])
        return cat

    @staticmethod
    def _frame_split(fr):
        for k in ("frame_type", "split", "subset"):
            if k in fr:
                return fr[k]
        return None

    def _collect_samples(self, split):
        samples, ann_cache = [], []
        object_to_idx, next_idx = {}, 0

        for cat in self.categories:
            ann_p = os.path.join(self.root_dir, cat, "frame_annotations.jgz")
            if not os.path.isfile(ann_p):
                continue
            frames = load_jgz(ann_p)

            seq_frames = defaultdict(list)
            for fr in frames:
                if (
                    self.subset
                    and (fr["sequence_name"], fr["frame_number"]) not in self.allowed_frames
                ):
                    continue
                if split != "all":
                    split_value = self._frame_split(fr)
                    if split_value and split_value != split:
                        continue
                if fr.get("mask", {}).get("mass", 0) < self.min_mask_mass:
                    continue
                seq_frames[fr["sequence_name"]].append(fr)

            for seq, fr_list in seq_frames.items():
                fr_list.sort(key=lambda f: f["frame_number"])

                if self.sequence_mode == "ref":
                    fr_list = fr_list[:1]
                elif self.sequence_mode == "query":
                    fr_list = fr_list[1:]

                if not fr_list:
                    continue

                obj_k = self._make_obj_key(seq, cat)
                if obj_k not in object_to_idx:
                    object_to_idx[obj_k] = next_idx
                    next_idx += 1

                for fr in fr_list:
                    img_path = os.path.join(self.root_dir, fr["image"]["path"])
                    pose = cam2world_to_world2cam(
                        fr["viewpoint"]["R"], fr["viewpoint"]["T"]
                    ).astype(np.float32)
                    samples.append((img_path, pose, obj_k))
                    ann_cache.append(fr)

        return samples, ann_cache, object_to_idx

    def _make_ref_query_split(self, obj2idx, samples, seed, n_query, avoid_neighbors):
        per_obj = defaultdict(list)
        for i, (_, _, k) in enumerate(samples):
            per_obj[k].append(i)

        ref, qry = [], []
        for k, idxs in per_obj.items():
            rng = random.Random(seed ^ int(hashlib.sha1(k.encode()).hexdigest(), 16))
            idxs = idxs.copy()

            if avoid_neighbors:
                for _ in range(10):
                    rng.shuffle(idxs)
                    if all(abs(a - b) > 1 for a, b in zip(idxs, idxs[1:])):
                        break
            else:
                rng.shuffle(idxs)

            qry_idxs = idxs[:n_query] if len(idxs) >= n_query else idxs
            ref_idxs = [i for i in idxs if i not in qry_idxs]
            qry.extend(qry_idxs)
            ref.extend(ref_idxs)

        ref.sort()
        qry.sort()
        return ref, qry

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_p, pose_np, obj_k = self.samples[idx]
        img = Image.open(img_p).convert("RGB")
        pose = torch.from_numpy(pose_np)

        ann = self._ann_cache[idx]
        m_path = os.path.join(self.root_dir, ann["mask"]["path"])
        mask = Image.open(m_path).convert("L")

        if self.mask_background:
            mask_np = np.array(mask) > 127
            img_np = np.array(img)
            img_np[~mask_np] = 255
            img = Image.fromarray(img_np)

        if self.crop:
            x0, y0, x1, y1 = square_bbox_from_mask(np.array(mask), self.crop_margin)
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(img.width, x1)
            y1 = min(img.height, y1)

            img = img.crop((x0, y0, x1, y1))
            if self.crop_resize:
                img = img.resize((self.crop_resize, self.crop_resize), Image.BILINEAR)

        if self.use_allo:
            pose = egocentric_to_allocentric(pose)

        if self.image_transform:
            img = self.image_transform(img)
        if self.pose_transform:
            pose = self.pose_transform(pose)

        return img, pose, self.object_to_idx[obj_k]

    def get_name(self):
        return "CO3D"


class ObjectBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        n_objects,
        n_reference,
        n_query,
        shuffle_objects=False,
        drop_last=False,
    ):
        self.n_objects = n_objects
        self.n_reference = n_reference
        self.n_query = n_query
        self.shuffle_objects = shuffle_objects
        self.drop_last = drop_last

        objects = list(dataset.indices_dict.keys())
        self.objects = [dataset.object_to_idx[obj] for obj in objects]

        self.indices_dict = {}
        for i, sample in enumerate(dataset.samples):
            obj_id = dataset.object_to_idx[sample[2]]
            self.indices_dict.setdefault(obj_id, []).append(i)

    def __len__(self):
        if self.drop_last:
            return len(self.objects) // self.n_objects
        return (len(self.objects) + self.n_objects - 1) // self.n_objects

    def __iter__(self):
        objects = self.objects.copy()
        if self.shuffle_objects:
            random.shuffle(objects)

        for i in range(0, len(objects), self.n_objects):
            batch_objects = objects[i : i + self.n_objects]
            self.objects_in_batch = len(batch_objects)
            batch_indices = []

            if self.drop_last and len(batch_objects) != self.n_objects:
                break

            for obj_id in batch_objects:
                object_indices = self.indices_dict[obj_id]
                if self.n_reference == -1:
                    batch_indices.extend(object_indices)
                else:
                    sampled_indices = random.sample(
                        object_indices, self.n_reference + self.n_query
                    )
                    batch_indices.extend(sampled_indices)

            yield batch_indices


class EvalBatchSampler(Sampler):
    def __init__(self, dataset, object_name, batch_size):
        self.object_name = object_name
        self.batch_size = batch_size
        self.indices_dict = dataset.indices_dict
        self.object_indices = self.indices_dict[object_name]

    def __len__(self):
        return (len(self.object_indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for i in range(0, len(self.object_indices), self.batch_size):
            yield self.object_indices[i : i + self.batch_size]