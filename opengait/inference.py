
import os
import os.path as osp
import argparse
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as tordata

from modeling import models

# from data.dataset import DataSet
from data.SimpleFolderDataset import SimpleFolderDataset
from data.collate_fn import CollateFn_Inference
import data.sampler as Samplers

from utils import get_msg_mgr
from utils import config_loader, get_ddp_module, params_count, get_msg_mgr, get_attr_from, get_valid_args

import cv2
from PIL import Image
import numpy as np
from einops import rearrange


parser = argparse.ArgumentParser(description='Main program for opengait.')
parser.add_argument('--local_rank', type=int, default=0,
                    help="passed by torch.distributed.launch module")
parser.add_argument('--cfgs', type=str,
                    default='configs/default.yaml', help="path of config file")
parser.add_argument('--phase', default='train',
                    choices=['train', 'test'], help="choose train or test phase")
parser.add_argument('--log_to_file', action='store_true',
                    help="log to file, default path is: output/<dataset>/<model>/<save_name>/<logs>/<Datetime>.txt")
opt = parser.parse_args()

def merge_am(images_path, merge_save_pth, B_num=8, S_num=30, padding=3, skip_num=1):
    # # init settings
    # B_num = 8  # batch size
    # S_num = 8  # total frames
    # padding = 3 

    # # folder settings
    # folder_path = '<your_path>/workpath/OpenGait-save/OpenGait20230726/visual/CCPG-D-08-SegAlignRGB12s/3-n*s'
    # folder_path = '<your_path>/workpath/OpenGait-save/OpenGait20230726/visual/CCPG-D-08-SegAlignRGB12s/2'
    # merge_save_pth = '<your_path>/workpath/OpenGait-save/OpenGait20230726/visual/CCPG-D-08-SegAlignRGB12s/'

    # selected frames
    file_names = sorted(os.listdir(images_path))

    # width / height
    first_image = Image.open(os.path.join(images_path, file_names[0]))
    image_width = first_image.width
    image_height = first_image.height

    # background plate
    output_width = B_num * (image_width + padding) - padding
    output_height = S_num * (image_height + padding) - padding
    output_image_random = Image.new('RGB', (output_width, output_height), color=(192, 192, 192))

    # insert image to background plate one by one
    x, y = 0, 0
    # for image_file in file_names:
    for _id, image_file in enumerate(file_names): 
        if _id % skip_num == 0:
            image = Image.open(os.path.join(images_path, image_file))
            output_image_random.paste(image, (x, y))
            x += image_width + padding
            if x >= output_width:
                x = 0
                y += image_height + padding

    # save figure
    save_name = 'merge_skip{}_'.format(skip_num) + images_path.rstrip('/').split('/')[-1] + '.png'
    output_image_random.save(os.path.join(merge_save_pth, save_name))

def active_map_visual(sils, outs, save_pth, lims):

    n, _, s, _, _ = outs.shape
    
    # # cut side pixels
    # # sils = sils[:, :, :, lims[0]:lims[1], lims[0]:lims[1]]
    # # outs = outs[:, :, :, lims[0]//4:lims[1]//4, lims[0]//4:lims[1]//4]
    # sils = sils[:, :, :, :, lims[0]:lims[1]]
    # outs = outs[:, :, :, :, lims[0]//4:lims[1]//4]

    # activte_map 
    activ_map = rearrange(outs,'n c s h w -> (n s) c h w')  # original heatmap <== 32*22
    activ_map = (activ_map**2).sum(1)
    a_n, a_h, a_w = activ_map.shape
    activ_map = activ_map.view(a_n, a_h * a_w)
    activ_map = F.normalize(activ_map.float(), p=2, dim=1)
    activ_map = activ_map.view(a_n, 1, a_h, a_w)
    activ_map_high = F.interpolate(activ_map, scale_factor=4, mode='bilinear', align_corners=True)  # upsample ==> 128*88
    # print('outs.shape: ', outs.shape)
    # print('activ_map_high.shape: ', activ_map_high.shape)
    # exit()
    _, c, ah, aw = activ_map_high.shape
    activ_map_high = activ_map_high.view(n, s, c, ah, aw).permute(0, 2, 1, 3, 4).contiguous()
    # activ_map_high = rearrange(activ_map_high, 't c h w -> n c s h w', n=outs.size(0), s=outs.size(2))

    # save figure
    n, c, s, h, w = sils.shape
    # am_sil_batches = sils.permute(0, 2, 1, 3, 4).contiguous().view(n*s, c, h, w)

    active_maps = []

    for _batch in range(n):
        for _frame in range(s):
            # sils/RGB
            am_sil = sils[_batch, :, _frame, ...].permute(1, 2, 0).contiguous().detach().cpu().numpy()
            am_sil = 255 * (am_sil - np.min(am_sil)) / (
                np.max(am_sil) - np.min(am_sil) + 1e-12
            )
            am_sil = np.uint8(np.floor(am_sil))

            # am_high
            am_h = activ_map_high[_batch, 0, _frame, ...].detach().cpu().numpy()
            am_h = 255 * (am_h - np.min(am_h)) / (
                np.max(am_h) - np.min(am_h) + 1e-12
            )
            am_h = np.uint8(np.floor(am_h))
            am_h = cv2.applyColorMap(am_h, cv2.COLORMAP_JET)

            # overlap
            overlapped = am_sil*0.3 + am_h*0.7
            overlapped[overlapped > 255] = 255
            overlapped = overlapped.astype(np.uint8)

            # save figure
            cv2.imwrite(os.path.join(save_pth, 'overlapped_batch_{}_frame_{}.png'.format(_batch, _frame)), overlapped)

            active_maps.append(overlapped)

    # return activ_map_high, torch.tensor(np.array(active_maps)).view(n,s,c,h,w) / 255.0
    return active_maps, None

def get_loader(seq_path, save_path, cfgs, train=False):
    sampler_cfg = cfgs['evaluator_cfg']['sampler']
    # dataset = DataSet(cfgs['data_cfg'], train)
    dataset = SimpleFolderDataset(seq_path, save_path, cfgs['data_cfg'], train)

    Sampler = get_attr_from([Samplers], sampler_cfg['type'])
    vaild_args = get_valid_args(Sampler, sampler_cfg, free_keys=[
        'sample_type', 'type'])
    sampler = Sampler(dataset, **vaild_args)

    loader = tordata.DataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        collate_fn=CollateFn_Inference(dataset.label_set, sampler_cfg),
        num_workers=cfgs['data_cfg']['num_workers'])
    return loader

def initialization(cfgs):
    msg_mgr = get_msg_mgr()
    engine_cfg = cfgs['evaluator_cfg']
    output_path = os.path.join('output/', cfgs['data_cfg']['dataset_name'],
                               cfgs['model_cfg']['model'], engine_cfg['save_name'])

    msg_mgr.init_logger(output_path, opt.log_to_file)
    msg_mgr.log_info(engine_cfg)

    model_cfg = cfgs['model_cfg']
    msg_mgr.log_info(model_cfg)

    # Model Initialization
    Model = getattr(models, model_cfg['model'])
    model = Model(cfgs, training=False)
    model = get_ddp_module(model)
    msg_mgr.log_info(params_count(model))
    msg_mgr.log_info("Model Initialization Finished!")

    return Model, model

def run_model(Model, model, seq_path, save_path, cfgs):

    # DataLoader & Data-Processing
    DataLoader = get_loader(seq_path, save_path, cfgs, train=False)

    # Model Prediction
    info_dict = Model.run_inference(model, DataLoader)  # odict_keys(['embeddings', 'labels'])

    # visual
    os.makedirs(save_path, exist_ok=True)

    outs = info_dict['outs']
    sils = info_dict['sils']

    # if sils.shape[1] == 1:
    #     sils = sils.repeat(1,3,1,1,1)
    activ_map_high, active_maps = active_map_visual(torch.tensor(sils).float(), torch.tensor(outs).float(), save_path, lims=[4,-4])
    merge_am(save_path, save_path, B_num=30, S_num=4, padding=3)

    # Save feature
    outputs = []  # list(['embeddings', 'labels'])
    for _, v in info_dict.items():
        outputs.append(v)
    for idx, feat in enumerate(outputs[0]):
        feat, lab = outputs[0][idx], outputs[1][idx]
        seq_path = osp.join(save_path, 'feat-pkl')
        # os.makedirs(seq_path, exist_ok=True)
        # pickle.dump(feat, open(os.path.join(seq_path, '{}_'.format(lab) + cfgs['model_cfg']['model'] + '.pkl'), 'wb'))

if __name__ == '__main__':
    torch.distributed.init_process_group('nccl', init_method='env://')
    if torch.distributed.get_world_size() != torch.cuda.device_count():
        raise ValueError("Expect number of availuable GPUs({}) equals to the world size({}).".format(
            torch.distributed.get_world_size(), torch.cuda.device_count()))
    
    cfgs = config_loader(opt.cfgs)
    Model, model = initialization(cfgs)

    # # **************************** #
    # # ** For a certain sequence ** #
    # # **************************** #
    # seq_path = cfgs['data_cfg']['dataset_root']
    # save_root = cfgs['data_cfg']['save_root']
    # save_path = osp.join(save_root, seq_path.split('/')[-1])
    # run_model(Model, model, seq_path, save_path, cfgs)
    
    # ***************************************** #
    # ******** For CASIA-B-like Folder ******** #
    # ***************************************** #
    dataset_root = cfgs['data_cfg']['dataset_root']
    save_root = cfgs['data_cfg']['save_root']
    for lab in sorted(os.listdir(dataset_root)):
        for typ in sorted(os.listdir(osp.join(dataset_root, lab))):
            for vie in sorted(os.listdir(osp.join(dataset_root, lab, typ))):
                seq_path = osp.join(dataset_root, lab, typ, vie)
                save_path = osp.join(save_root, lab, typ, vie)
                run_model(Model, model, seq_path, save_path, cfgs)
