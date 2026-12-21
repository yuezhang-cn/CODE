import os
import pickle
import logging
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from .data_util import crop_pc, voxelize
from .build import DATASETS


@DATASETS.register_module()
class IntraDataset(Dataset):
    classes = ['vessel', 'aneurysm']
    num_classes = 2
    num_per_class = np.array([180697, 57748], dtype=np.int32)
    class2color = {'vessel': [0, 0, 255],
                   'aneurysm': [255, 0, 0]}
    cmap = [*class2color.values()]
    gravity_dim = 2

    def __init__(self,
                 data_root: str = 'data/IntrA',
                 test_fold: int = 4,
                 voxel_size: float = 0.04,
                 voxel_max=None,
                 split: str = 'train',
                 transform=None,
                 loop: int = 1,
                 presample: bool = False,
                 variable: bool = False,
                 shuffle: bool = True,
                 ):

        super().__init__()
        self.split, self.voxel_size, self.transform, self.voxel_max, self.loop = \
            split, voxel_size, transform, voxel_max, loop
        self.presample = presample
        self.variable = variable
        self.shuffle = shuffle

        raw_root = os.path.join(data_root, 'raw')
        self.raw_root = raw_root
        # Load 5-fold cross-validation splits
        split_dir = os.path.join(data_root, 'IntrA-master/fileSplit/seg')
        self.fold_samples = self._load_folds(split_dir)
        # Determine sample list based on split and test_fold
        if split == 'train':
            self.sample_ids = []
            for i in range(5):
                if i != test_fold:
                    self.sample_ids.extend(self.fold_samples[i])
        else:
            self.sample_ids = self.fold_samples[test_fold]

        processed_root = os.path.join(data_root, 'processed')
        filename = os.path.join(
            processed_root, f'intra_{split}_fold{test_fold}_{voxel_size:.3f}_{str(voxel_max)}.pkl')
        if presample and not os.path.exists(filename):
            np.random.seed(0)
            self.data = []
            for sample_id in tqdm(self.sample_ids, desc=f'Loading IntrA {split} split on Test Fold {test_fold}'):
                data_path = os.path.join(self.raw_root, f'AN{sample_id}_norm.npy')
                cdata = np.load(data_path).astype(np.float32)
                cdata[:, :3] -= np.min(cdata[:, :3], 0)
                if voxel_size:
                    coord, feat, label = cdata[:, 0:3], cdata[:, 3:6], cdata[:, 6:7]
                    uniq_idx = voxelize(coord, voxel_size)
                    coord, feat, label = coord[uniq_idx], feat[uniq_idx], label[uniq_idx]
                    cdata = np.hstack((coord, feat, label))
                self.data.append(cdata)
            npoints = np.array([len(data) for data in self.data])
            logging.info('split: %s, median npoints %.1f, avg num points %.1f, std %.1f' % (
                self.split, np.median(npoints), np.average(npoints), np.std(npoints)))
            os.makedirs(processed_root, exist_ok=True)
            with open(filename, 'wb') as f:
                pickle.dump(self.data, f)
                print(f"{filename} saved successfully")
        elif presample:
            with open(filename, 'rb') as f:
                self.data = pickle.load(f)
                print(f"{filename} load successfully")
        self.data_idx = np.arange(len(self.sample_ids))
        assert len(self.data_idx) > 0
        logging.info(f"\nTotally {len(self.data_idx)} samples in {split} set")

    def _load_folds(self, split_dir):
        """Load 5-fold cross-validation splits"""
        folds = []
        for i in range(5):
            fold_file = os.path.join(split_dir, f'annSplit_{i}.txt')
            ids = []
            with open(fold_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        import re
                        match = re.search(r'AN([\d-]+)', line)
                        if match:
                            ids.append(match.group(1))
            folds.append(ids)
        return folds

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)]
        sample_id = self.sample_ids[data_idx]
        if self.presample:
            coord, feat, label = np.split(self.data[data_idx], [3, 6], axis=1)
        else:
            data_path = os.path.join(
                self.raw_root, f'AN{sample_id}_norm.npy')
            cdata = np.load(data_path).astype(np.float32)
            cdata[:, :3] -= np.min(cdata[:, :3], 0)
            coord, feat, label = cdata[:, :3], cdata[:, 3:6], cdata[:, 6:7]
            coord, feat, label = crop_pc(
                coord, feat, label, self.split, self.voxel_size, self.voxel_max,
                downsample=not self.presample, variable=self.variable, shuffle=self.shuffle)
            # TODO: do we need to -np.min in cropped data?
        label = label.squeeze(-1).astype(np.int64)
        data = {'pos': coord, 'x': feat, 'y': label}
        # pre-process.
        if self.transform is not None:
            data = self.transform(data)

        if 'heights' not in data.keys():
            data['heights'] = torch.from_numpy(coord[:, self.gravity_dim:self.gravity_dim + 1].astype(np.float32))
        return data

    def __len__(self):
        return len(self.data_idx) * self.loop
        # return 1   # debug


"""debug
from openpoints.dataset import vis_multi_points
import copy
old_data = copy.deepcopy(data)
if self.transform is not None:
    data = self.transform(data)
vis_multi_points([old_data['pos'][:, :3], data['pos'][:, :3].numpy()], colors=[old_data['x'][:, :3]/255.,data['x'][:, :3].numpy()])
"""