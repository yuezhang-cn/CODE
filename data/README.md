# Prepare Datasets for CODE

## ModelNet40
### Download
```commandline
mkdir -p data/ModelNet40Ply2048
cd data/ModelNet40Ply2048
wget https://shapenet.cs.stanford.edu/media/modelnet40_normal_resampled.zip
```
### Structure
Organize the dataset as follows:
```commandline
data
 |--- ModelNet40Ply2048
            |--- modelnet40_ply_hdf5_2048
```

## ShapeNetPart
### Download
```commandline
cd data && mkdir ShapeNetPart && cd ShapeNetPart
gdown https://drive.google.com/uc?id=1W3SEE-dY1sxvlECcOwWSDYemwHEUbJIS
tar -xvf shapenetcore_partanno_segmentation_benchmark_v0_normal.tar
```
### Structure
Organize the dataset as follows:
```commandline
data
 |--- ShapeNetPart
        |--- shapenetcore_partanno_segmentation_benchmark_v0_normal
                |--- train_test_split
                      |--- shuffled_train_file_list.json
                      |--- ...
                |--- 02691156
                      |--- 1a04e3eab45ca15dd86060f189eb133.txt
                      |--- ...               
                |--- 02773838
                |--- synsetoffset2category.txt
                |--- processed
                        |--- trainval_2048_fps.pkl
                        |--- test_2048_fps.pkl
```

## IntrA
### Download
```commandline
cd data
gdown https://drive.google.com/drive/folders/1yjLdofRRqyklgwFOC0K4r7ee1LPKstPh
```
### Structure
Organize the dataset as follows:
```commandline
data
 |--- IntrA
        |--- annotated/
        |       |--- ad/
        |       |--- obj/
        |--- generated/
                |--- aneurysm/
                |       |--- ad/
                |       |--- obj/
                |--- vessel/
                        |--- ad/
                        |--- obj/
```