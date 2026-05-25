# Inference_DeepGaitV2_gait3d
CUDA_VISIBLE_DEVICES=0 \
python -m torch.distributed.launch \
--master_port 12345 \
--nproc_per_node=1 \
opengait/inference.py \
--cfgs ./configs/deepgaitv2/Inference_DeepGaitV2_gait3d.yaml \
--phase test