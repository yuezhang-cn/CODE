# Getting Started with CODE

This document provides a brief intro of the usage of CODE.

## Training and Testing

### ModelNet40
```
# train
CUDA_VISIBLE_DEVICES=0 python examples/classification/main.py --cfg cfgs/modelnet40ply2048/PCM.yaml
# test
CUDA_VISIBLE_DEVICES=0 python examples/classification/main.py --cfg cfgs/modelnet40ply2048/PCM.yaml mode=test --pretrained_path /path/to/PCM.pth
```
### ShapeNetPart
```
# train
CUDA_VISIBLE_DEVICES=0 python examples/shapenetpart/main.py --cfg cfgs/shapenetpart/PCM.yaml
# test
CUDA_VISIBLE_DEVICES=0 python examples/shapenetpart/main.py --cfg cfgs/shapenetpart/PCM.yaml mode=test --pretrained_path /path/to/PCM.pth
```
### IntrA
```
# segmentation
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py --cfg cfgs/intra/PCM.yaml dataset.common.test_fold=0,1,2,3,4
# classification
CUDA_VISIBLE_DEVICES=0 python examples/intra_cls/main.py --cfg cfgs/intra_cls/PCM.yaml dataset.common.test_fold=0,1,2,3,4
```