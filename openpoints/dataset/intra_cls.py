import os
import re
import logging
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from .data_util import crop_pc, voxelize
from .build import DATASETS


@DATASETS.register_module()
class IntraClsDataset(Dataset):
    """
    IntrA dataset for binary classification (normal vs aneurysm).
    Global label is determined by the split file: ann_clsSplit -> 1, negSplit -> 0.
    Files are loaded from 'raw/' for annotated data, and 'raw/generated/' for generated data.
    """
    classes = ['vessel', 'aneurysm']
    num_classes = 2

    def __init__(self,
                 data_root: str = 'data/IntrA',
                 test_fold: int = 0,
                 voxel_size: float = 0.04,
                 voxel_max: int = 1024,
                 split: str = 'train',
                 transform=None,
                 loop: int = 1,
                 shuffle: bool = True,
                 use_normals: bool = True,
                 **kwargs
                 ):
        super().__init__()
        self.split = split
        self.voxel_size = voxel_size
        self.transform = transform
        self.voxel_max = voxel_max
        self.loop = loop
        self.shuffle = shuffle
        self.use_normals = use_normals

        self.raw_root = os.path.join(data_root, 'raw')

        # 分类划分文件路径
        split_dir = os.path.join(data_root, 'IntrA-master/fileSplit/cls')

        # 加载 5 折划分（每个元素为 (file_path, global_label, is_generated)）
        self.fold_samples = self._load_folds(split_dir)

        # 根据 split 合并样本
        if split == 'train':
            self.samples = []
            for i in range(5):
                if i != test_fold:
                    self.samples.extend(self.fold_samples[i])
        else:
            self.samples = self.fold_samples[test_fold]

        self.data_idx = np.arange(len(self.samples))
        assert len(self.data_idx) > 0
        logging.info(f"\nTotally {len(self.data_idx)} samples in {split} set")

    def _load_folds(self, split_dir):
        """加载 cls 划分文件，返回每个折的 (file_path, global_label, is_generated) 列表"""
        folds = []
        for i in range(5):
            samples = []

            # 正样本（动脉瘤）：ann_clsSplit_i.txt，标签 1
            ann_file = os.path.join(split_dir, f'ann_clsSplit_{i}.txt')
            with open(ann_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        is_generated = 'generated' in line
                        samples.append((line, 1, is_generated))

            # 负样本（正常血管）：negSplit_i.txt，标签 0
            neg_file = os.path.join(split_dir, f'negSplit_{i}.txt')
            with open(neg_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        is_generated = 'generated' in line
                        samples.append((line, 0, is_generated))

            folds.append(samples)
        return folds

    def _get_npy_path(self, line, is_generated):
        """根据划分文件中的路径，找到对应的 .npy 文件路径"""
        basename = os.path.basename(line)              # 如 ArteryObjAN117-2_addon.ad 或 AN117-_norm.ad
        npy_name = basename.replace('.ad', '.npy')     # 如 ArteryObjAN117-2_addon.npy 或 AN117-_norm.npy

        if is_generated:
            return os.path.join(self.raw_root, 'generated', npy_name)
        else:
            return os.path.join(self.raw_root, npy_name)

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)]
        line, global_label, is_generated = self.samples[data_idx]

        data_path = self._get_npy_path(line, is_generated)
        cdata = np.load(data_path).astype(np.float32)

        # 平移对齐（与分割预处理一致）
        cdata[:, :3] -= np.min(cdata[:, :3], 0)

        # 只取坐标和法向，逐点标签不使用
        coord, feat = cdata[:, :3], cdata[:, 3:6]

        # 裁剪/下采样（使用占位标签，不影响分类）
        pseudo_label = np.zeros((coord.shape[0], 1), dtype=np.float32)
        coord, feat, _ = crop_pc(coord, feat, pseudo_label, self.split,
                                 self.voxel_size, self.voxel_max,
                                 downsample=True, variable=False, shuffle=self.shuffle)

        # 构造数据字典
        data = {'pos': coord, 'y': np.int64(global_label)}

        if self.transform is not None:
            data = self.transform(data)
        
        if self.use_normals:
            feat_tensor = torch.from_numpy(feat).float()        # (N, 3)
            data['x'] = torch.cat((data['pos'], feat_tensor), dim=1)  # (N, 6)

        if 'heights' not in data.keys():
            data['heights'] = torch.from_numpy(coord[:, 2:3].astype(np.float32))

        return data

    def __len__(self):
        return len(self.data_idx) * self.loop