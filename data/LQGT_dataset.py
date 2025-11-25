# 文件用途：LQGTDataset，配对有雾图和无雾图的数据集
# 修改日期：2024-06-22
# 本次修改：集成RA-Depth深度图推理，实现训练时自动生成深度图
# -----------------------------
import os
import random
import sys

import cv2
import lmdb
import numpy as np
import torch
import torch.utils.data as data

try:
    sys.path.append("../results")
    import data.util as util
except ImportError:
    pass

from depth_model.infer_depth import RA_Depth_Infer  # 2024-06-22 新增：引入深度图推理模块


class LQGTDataset(data.Dataset):
    """
    Read LR (Low Quality, here is LR) and GT image pairs.
    The pair is ensured by 'sorted' function, so please check the name convention.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        # self.LR_paths, self.GT_paths = None, None
        # self.LR_env, self.GT_env = None, None  # environment for lmdb
        self.LR_paths, self.GT_paths, self.LRdepth_paths, self.GTdepth_paths = None, None, None, None
        self.LR_env, self.GT_env, self.LRdepth_env, self.GTdepth_env = None, None, None, None  # environment for lmdb
        self.LR_size, self.GT_size = opt["LR_size"], opt["GT_size"]

        # read image list from lmdb or image files
        if opt["data_type"] == "lmdb":
            self.LR_paths, self.LR_sizes = util.get_image_paths(
                opt["data_type"], opt["dataroot_LQ"]
            )
            self.GT_paths, self.GT_sizes = util.get_image_paths(
                opt["data_type"], opt["dataroot_GT"]
            )
            self.LRdepth_paths, self.LR_sizes = util.get_image_paths(
                opt["data_type"], opt["dataroot_LQdepth"]
            )
            self.GTdepth_paths, self.GT_sizes = util.get_image_paths(
                opt["data_type"], opt["dataroot_GTdepth"]
            )
        elif opt["data_type"] == "img":
            self.LR_paths = util.get_image_paths(
                opt["data_type"], opt["dataroot_LQ"]
            )  # LR list
            self.GT_paths = util.get_image_paths(
                opt["data_type"], opt["dataroot_GT"]
            )  # GT list
            self.LRdepth_paths = util.get_image_paths(
                opt["data_type"], opt["dataroot_LQdepth"]
            )  # LR list
            self.GTdepth_paths = util.get_image_paths(
                opt["data_type"], opt["dataroot_GTdepth"]
            )  # GT list
        else:
            print("Error: data_type is not matched in Dataset")
        assert self.GT_paths, "Error: GT paths are empty."
        if self.LR_paths and self.GT_paths:
            assert len(self.LR_paths) == len(
                self.GT_paths
            ), "GT and LR datasets have different number of images - {}, {}.".format(
                len(self.LR_paths), len(self.GT_paths)
            )
        self.random_scale_list = [1]
        # 2024-06-22 新增：初始化深度图生成器，实现训练时自动生成深度图，去除对深度图文件的依赖
        self.depth_infer = RA_Depth_Infer()

    def _init_lmdb(self):
        # https://github.com/chainer/chainermn/issues/129
        self.GT_env = lmdb.open(
            self.opt["dataroot_GT"],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.LR_env = lmdb.open(
            self.opt["dataroot_LQ"],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.GTdepth_env = lmdb.open(
            self.opt["dataroot_GTdepth"],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.LRdepth_env = lmdb.open(
            self.opt["dataroot_LQdepth"],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def __getitem__(self, index):
        if self.opt["data_type"] == "lmdb":
            if (self.GT_env is None) or (self.LR_env is None):
                self._init_lmdb()

        GT_path, LR_path = None, None
        scale = self.opt["scale"] if self.opt["scale"] else 1
        GT_size = self.opt["GT_size"]
        LR_size = self.opt["LR_size"]

        # get GT image
        GT_path = self.GT_paths[index]
        if self.opt["data_type"] == "lmdb":
            resolution = [int(s) for s in self.GT_sizes[index].split("_")]
        else:
            resolution = None
        img_GT = util.read_img(
            self.GT_env, GT_path, resolution
        )  # return: Numpy float32, HWC, BGR, [0,1]

        # get LR image
        if self.LR_paths:  # LR exist
            LR_path = self.LR_paths[index]
            if self.opt["data_type"] == "lmdb":
                resolution = [int(s) for s in self.LR_sizes[index].split("_")]
            else:
                resolution = None
            img_LR = util.read_img(self.LR_env, LR_path, resolution)
        else:  # down-sampling on-the-fly
            # randomly scale during training
            if self.opt["phase"] == "train":
                random_scale = random.choice(self.random_scale_list)
                H_s, W_s, _ = img_GT.shape

                def _mod(n, random_scale, scale, thres):
                    rlt = int(n * random_scale)
                    rlt = (rlt // scale) * scale
                    return thres if rlt < thres else rlt

                H_s = _mod(H_s, random_scale, scale, GT_size)
                W_s = _mod(W_s, random_scale, scale, GT_size)
                img_GT = cv2.resize(
                    np.copy(img_GT), (W_s, H_s), interpolation=cv2.INTER_LINEAR
                )
                # force to 3 channels
                if img_GT.ndim == 2:
                    img_GT = cv2.cvtColor(img_GT, cv2.COLOR_GRAY2BGR)

            H, W, _ = img_GT.shape
            # using matlab imresize
            img_LR = util.imresize(img_GT, 1 / scale, True)
            if img_LR.ndim == 2:
                img_LR = np.expand_dims(img_LR, axis=2)

        # 2024-06-22 修改：不再读取深度图文件，直接用RA-Depth推理生成
        # 保证输入为RGB顺序，归一化到[0,1]
        img_GT_rgb = img_GT[:, :, [2, 1, 0]] if img_GT.shape[2] == 3 else img_GT
        img_LR_rgb = img_LR[:, :, [2, 1, 0]] if img_LR.shape[2] == 3 else img_LR
        img_GTdepth = self.depth_infer.infer(img_GT_rgb)
        img_LRdepth = self.depth_infer.infer(img_LR_rgb)
        # 2024-06-22 新增：用cv2.resize将深度图resize到与原图一致，防止特征拼接shape不一致
        img_GTdepth = cv2.resize(img_GTdepth, (img_GT.shape[1], img_GT.shape[0]), interpolation=cv2.INTER_LINEAR)
        img_LRdepth = cv2.resize(img_LRdepth, (img_LR.shape[1], img_LR.shape[0]), interpolation=cv2.INTER_LINEAR)
        img_GTdepth = torch.from_numpy(img_GTdepth).unsqueeze(0).float().repeat(3, 1, 1)  # 2024-06-22 repeat(3,1,1) 适配网络
        img_LRdepth = torch.from_numpy(img_LRdepth).unsqueeze(0).float().repeat(3, 1, 1)  # 2024-06-22 repeat(3,1,1) 适配网络

        # 后续流程保持不变，img_GT/img_LR转为tensor
        if img_GT.shape[2] == 3:
            img_GT = img_GT[:, :, [2, 1, 0]]
            img_LR = img_LR[:, :, [2, 1, 0]]
        img_GT = torch.from_numpy(
            np.ascontiguousarray(np.transpose(img_GT, (2, 0, 1)))
        ).float()
        img_LR = torch.from_numpy(
            np.ascontiguousarray(np.transpose(img_LR, (2, 0, 1)))
        ).float()

        if LR_path is None:
            LR_path = GT_path

        return {"LQ": img_LR, "GT": img_GT, "LQ_path": LR_path, "GT_path": GT_path,
                "LQdepth": img_LRdepth, "GTdepth": img_GTdepth, "LQdepth_path": LR_path,
                "GTdepth_path": GT_path}

    def __len__(self):
        return len(self.GT_paths)


if __name__ == "__main__":
    print(1)
