"""" Modified version of https://github.com/jeffwen/road_building_extraction/blob/master/src/utils/data_utils.py """
from __future__ import print_function, division
from torch.utils.data import Dataset
from skimage import io
import glob
import os
import torch
from torchvision import transforms
import cv2
import h5py
import argparse
import scipy.io as scio

class ImageDataset(Dataset):
    """Massachusetts Road and Building dataset"""

    def __init__(self, hp, train=True, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with image paths
            train_valid_test (string): 'train', 'valid', or 'test'
            root_dir (string): 'mass_roads', 'mass_roads_crop', or 'mass_buildings'
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.train = train
        self.path = hp.train if train else hp.valid
        # 分割掩码图
        self.mask_list = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_labels_crop", "*.png"), recursive=True
        )
        # 分割点掩码图
        self.mask_list_points = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_sampling_labels_crop", "*.png"), recursive=True
        )

        # 这个没用到
        self.mask_list_key_points = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_key_points_labels_crop", "*.png"), recursive=True
        )

        # 原图
        self.image_list = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_images_crop", "*.png"), recursive=True
        )
        # print(self.mask_list)

        # edge mat
        # 边标签图
        self.edge_list = glob.glob(
            os.path.join(self.path, "line_train_edge_4_crop", "*.mat"), recursive=True
        )

        # point mat
        self.point_list = glob.glob(
            os.path.join(self.path, "train_patch2point_8_crop", "*.mat"), recursive=True
        )
        self.transform = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        imagepath = self.image_list[idx]
        imagename = imagepath[67::]
        # edge_label = self.edge_list[idx]
        # point_label = self.point_list[idx]
        # print(edge_label.shape)
        # print(type(edge_label))
        maskpath = imagepath.replace("train_images_crop", "train_labels_crop")
        maskpath = maskpath.replace('sat', 'gt')

        maskpath_points = imagepath.replace('train_images_crop', 'train_sampling_labels_crop')
        maskpath_points = maskpath_points.replace('sat', 'gt')

        maskpath_key_points = imagepath.replace('train_images_crop', 'train_key_point_labels_crop')
        maskpath_key_points = maskpath_key_points.replace('sat', 'gt')

        maskpath_edge = imagepath.replace("train_images_crop", "line_train_edges_4_crop")
        maskpath_edge = maskpath_edge.replace('sat', 'gt')
        maskpath_edge = maskpath_edge.replace('png', 'mat')
        # maskpath_patch2point = imagepath.replace("train_images_crop", "train_patch2point_8_crop")
        # maskpath_patch2point = maskpath_patch2point.replace('sat', 'gt')
        # maskpath_patch2point = maskpath_patch2point.replace('png', 'mat')

        image = cv2.imread(imagepath)
        mask = cv2.imread(maskpath)
        mask_points = cv2.imread(maskpath_points)
        # mask_key_points = cv2.imread(maskpath_key_points)
        # mask_edge = cv2.imread(maskpath_edge)
        # mask_patch2point = cv2.imread(maskpath_patch2point)
        mask_edge = scio.loadmat(maskpath_edge)['edge_data']
        # mask_patch2point = scio.loadmat(maskpath_patch2point)['point_data']
        # mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        # 将数据转为单通道的图片
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask_points = cv2.cvtColor(mask_points, cv2.COLOR_BGR2GRAY)
        # mask_key_points = cv2.cvtColor(mask_key_points, cv2.COLOR_BGR2GRAY)
        # mask_key_points[mask_key_points>0] = 255
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # mask = mask.reshape(1, mask.shape[0], mask.shape[1])

        # if mask.max() > 1:
        #     mask = mask / 255
        # image = image.reshape(1, image.shape[0], image.shape[1])

        sample = {"image": image, "mask": mask, "mask_points": mask_points,
                  "edge": mask_edge, "name": imagename}

        if self.transform:
            sample = self.transform(sample)

        return sample

class ImageDataset_valid(Dataset):
    """Massachusetts Road and Building dataset"""

    def __init__(self, hp, train=True, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with image paths
            train_valid_test (string): 'train', 'valid', or 'test'
            root_dir (string): 'mass_roads', 'mass_roads_crop', or 'mass_buildings'
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.train = train
        self.path = hp.valid
        self.mask_list = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_labels_crop", "*.png"), recursive=True
        )
        self.mask_list_points = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_sampling_labels_crop", "*.png"), recursive=True
        )
        self.image_list = glob.glob(
            # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
            os.path.join(self.path, "train_images_crop", "*.png"), recursive=True
        )
        # self.mask_list_key_points = glob.glob(
        #     # os.path.join(self.path, "train_labels_crop", "*.jpg"), recursive=True
        #     os.path.join(self.path, "train_key_point_labels_crop", "*.png"), recursive=True
        # )
        # self.transform = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        imagepath = self.image_list[idx]
        # print(edge_label.shape)
        # print(type(edge_label))
        maskpath = imagepath.replace("train_images_crop", "train_labels_crop")
        maskpath = maskpath.replace('sat', 'gt')
        maskpath_points = imagepath.replace('train_images_crop', 'train_sampling_labels_crop')
        # imagepath = imagepath.replace('.tif', '.tiff')
        maskpath_points = maskpath_points.replace('sat', 'gt')

        # maskpath_key_points = imagepath.replace('train_images_crop', 'train_key_point_labels_crop')
        # maskpath_key_points = maskpath_key_points.replace('sat', 'gt')
        # print(imagepath)
        # print(maskpath)
        # image = io.imread(imagepath)
        image = cv2.imread(imagepath)
        # image = cv2.resize(image, (256, 256))
        # image = cv2.resize(imagepath, (512, 512))
        # image = io.imread(imagepath)
        # print(imagepath)

        # mask = io.imread(maskpath)
        mask = cv2.imread(maskpath)
        mask_points = cv2.imread(maskpath_points)
        # mask_key_points = cv2.imread(maskpath_key_points)
        # mask_key_points = cv2.cvtColor(mask_key_points, cv2.COLOR_BGR2GRAY)
        # mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        # 将数据转为单通道的图片
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask_points = cv2.cvtColor(mask_points, cv2.COLOR_BGR2GRAY)
        # mask_key_points[mask_key_points>0] = 255
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # mask = mask.reshape(1, mask.shape[0], mask.shape[1])

        # if mask.max() > 1:
        #     mask = mask / 255
        # image = image.reshape(1, image.shape[0], image.shape[1])

        sample = {"image": image, "mask": mask, "mask_points": mask_points}

        if self.transform:
            sample = self.transform(sample)

        return sample

class ToTensorTarget(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # sat_img, map_img = sample["sat_img"], sample["map_img"]

        image, mask, mask_points, edge_label, image_name = sample["image"], sample["mask"], \
                                            sample["mask_points"],sample["edge"], \
                                            sample["name"]

        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W

        return {
            "image": transforms.functional.to_tensor(image),
            "mask": torch.from_numpy(mask).unsqueeze(0).float().div(255),
            "mask_points": torch.from_numpy(mask_points).unsqueeze(0).float().div(255),
            # "mask_key_points": torch.from_numpy(mask_key_points).unsqueeze(0).float().div(255),
            "edge": torch.from_numpy(edge_label),
            # "point": torch.from_numpy(point_label),
            "name": image_name
        }  # unsqueeze for the channel dimension

class ToTensorTarget_valid(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # sat_img, map_img = sample["sat_img"], sample["map_img"]

        image, mask, mask_points, mask_key_points = sample["image"], sample["mask"], sample["mask_points"], sample["mask_key_points"]

        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W

        return {
            "image": transforms.functional.to_tensor(image),
            "mask": torch.from_numpy(mask).unsqueeze(0).float().div(255),
            "mask_points": torch.from_numpy(mask_points).unsqueeze(0).float().div(255),
            # "mask_key_points": torch.from_numpy(mask_key_points).unsqueeze(0).float().div(255),
        }  # unsqueeze for the channel dimension

class NormalizeTarget(transforms.Normalize):
    """Normalize a tensor and also return the target"""

    def __call__(self, sample):
        return {
            "sat_img": transforms.functional.normalize(
                sample["sat_img"], self.mean, self.std
            ),
            "map_img": sample["map_img"],
        }

# https://discuss.pytorch.org/t/simple-way-to-inverse-transform-normalization/4821/3
class UnNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        """
        Args:
            tensor (Tensor): Tensor image of size (C, H, W) to be normalized.
        Returns:
            Tensor: Normalized image.
        """
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
            # The normalize code -> t.sub_(m).div_(s)
        return tensor
