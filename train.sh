
### CCPG-D dataset
# Gait-X on CCPG-D dataset (8 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_CCPG_D_8frames_for_ablation.yaml --phase train --log_to_file
# Gait-X on CCPG-D dataset (30 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_CCPG_D_30frames_for_main_table.yaml --phase train --log_to_file

### SUSTech1K dataset
# Gait-X on SUSTech1K dataset (8 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_SUSTech1K_8frames_for_ablation.yaml --phase train --log_to_file
# Gait-X on SUSTech1K dataset (30 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_SUSTech1K_30frames_for_main_table.yaml --phase train --log_to_file

### CASIA-B dataset
# Gait-X on CASIA-B dataset (8 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_CASIAB_8frames_for_ablation.yaml --phase train --log_to_file
# Gait-X on CASIA-B dataset (30 frames)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --master_port 12345 --nproc_per_node=8 opengait/main.py --cfgs ./configs/GaitX/GaitX_CASIAB_30frames_for_main_table.yaml --phase train --log_to_file
