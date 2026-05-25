# Gait-X

Official code for "[ICCV 2025] Gait-X: Exploring X modality for Generalized Gait Recognition".

## Framework

<p align="center">
  <img src="asset/gaitx_figure2.png" width="90%"/>
  <br>
  <!-- <em>Figure 2.</em> -->
</p>

<p align="center">
  <img src="asset/gaitx_figure3.png" width="90%"/>
  <br>
  <!-- <em>Figure 3.</em> -->
</p>

## Getting Started
  
  Clone this repo. and install dependencies

  ```
  $ git clone git@github.com:wzb-bupt/Gait-X.git
  $ cd Gait-X
  ```

  ```
  $ conda create -n gaitx python==3.8 -y
  $ conda activate gaitx
  $ pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
  $ pip install pyyaml opencv-python tqdm py7zr kornia einops scikit-learn matplotlib imageio tensorboard==2.11.2 torchjpeg==0.9.29
  ```
  _Note:_ Our results are all evaluated on `torch1.13.1+cu117 + Python3.8 + GeForce RTX 3090`.

## Dataset Preparation (CCPG / SUSTech1K / CASIA-B)
  - CCPG-D [Download_URL](https://github.com/BNU-IVC/CCPG)
  ```
  python -u ./datasets/GaitX_Pretreatment/CCPG_pretreatment_GaitX.py \
      --sil_path <your_path>/CCPG/Silhouette/CCPG_G_SIL/ \
      --rgb_path <your_path>/CCPG/RGB/CCPG_D_RGB/ \
      --output_path <your_path>/CCPG/CCPG-D-GaitX-128-88-pkl/ \
      --img_size 128 \
      2>&1 | tee CCPG_pretreatment_D_GaitX_128_88.log
  ```

  - SUSTech1K [Download_URL](https://lidargait.github.io/)
  ```
  python -u ./datasets/GaitX_Pretreatment/SUSTech1K_pretreatment_GaitX.py \
      --sil_path <your_path>/SUSTech1K/SUSTech1K-Released-2023/ \
      --rgb_path <your_path>/SUSTech1K/SUSTech1K-Released-2023/ \
      --output_path <your_path>/SUSTech1K/SUSTech1K-GaitX-128-88-pkl/ \
      --img_size 128 \
      2>&1 | tee SUSTech1K_pretreatment_GaitX_128_88.log
  ```

  - CASIA-B [Download_URL](http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp)
  ```
  python -u ./datasets/GaitX_Pretreatment/CASIAB_pretreatment_GaitX.py \
      --sil_path <your_path>/CASIA-B/parsing/ \
      --rgb_path <your_path>/CASIA-B/parsing/ \
      --output_path <your_path>/CASIA-B/CASIA-B-GaitX-128-88-pkl/ \
      --img_size 128 \
      2>&1 | tee CASIA_B_pretreatment_GaitX_128_88.log
  ```
  
  After the above pretreatment, you will get the following folder structure for each dataset:
  ```
  <output_path>/
  └── <id>/                              # subject id
      └── <type>/                        # walking type
          └── <view>/                    # camera view
              ├── 00-<view>-ResizeRGBs.pkl
              └── 01-<view>-ResizeSils.pkl
  ```

## Training & Test Model

By default each script launches with 8 GPUs (`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` and `--nproc_per_node=8`). Adjust both flags to match the number of GPUs available on your machine.

```
sh train.sh
```
```
sh test.sh
```



## Visualization

<p align="center">
  <img src="asset/gaitx_figure6.png" width="90%"/>
  <br>
  <!-- <em>Figure 6.</em> -->
</p>

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2025gait,
  title={Gait-X: Exploring X modality for generalized gait recognition},
  author={Wang, Zengbin and Hou, Saihui and Li, Junjie and Liu, Xu and Cao, Chunshui and Huang, Yongzhen and Wang, Siye and Zhang, Man},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={13259--13269},
  year={2025}
}
```

## Acknowledgement

This project is built on top of [OpenGait](https://github.com/ShiqiYu/OpenGait), an open-source framework for gait recognition research. We thank the OpenGait authors for their excellent work.
