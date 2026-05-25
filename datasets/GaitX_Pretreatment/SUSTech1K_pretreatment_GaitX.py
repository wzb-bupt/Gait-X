import os
import pickle
import numpy as np
import cv2
from tqdm import tqdm
import argparse
import logging
# from kornia import morphology as morph

# usage
# python -u SUSTech1K_pretreatment_GaitX.py \
# --sil_path <your_path>/SUSTech1K/SUSTech1K-Released-2023/ \
# --rgb_path <your_path>/SUSTech1K/SUSTech1K-Released-2023/ \
# --output_path <your_path>/SUSTech1K/SUSTech1K-GaitX-128-88-pkl/ \
# --img_size 128 \
# 2>&1 | tee SUSTech1K_pretreatment_GaitX_128_88.log

# T_W = 88
# T_H = 128

def cut_sil_rgb(sil, rgb, T_H, T_W):
    # ########### Silhouette ###########
    # A silhouette contains too little white pixels
    # might be not valid for identification.
    # Get the top and bottom point
    y = sil.sum(axis=1)
    y_top = (y != 0).argmax(axis=0)
    y_btm = (y != 0).cumsum(axis=0).argmax(axis=0)
    sil = sil[y_top:y_btm + 1, :]
    # As the height of a person is larger than the width,
    # use the height to calculate resize ratio.
    _r = sil.shape[1] / sil.shape[0]
    _t_w = int(T_H * _r)
    sil = cv2.resize(sil, (_t_w, T_H), interpolation=cv2.INTER_AREA)
    # Get the median of x axis and regard it as the x center of the person.
    sum_point = sil.sum()
    sum_column = sil.sum(axis=0).cumsum()
    x_center = -1
    for i in range(sum_column.size):
        if sum_column[i] > sum_point / 2:
            x_center = i
            break
    if x_center < 0:
        return None
    h_T_W = int(T_W / 2)
    left = x_center - h_T_W
    right = x_center + h_T_W
    flag = False
    if left <= 0 or right >= sil.shape[1]:
        flag = True
        left += h_T_W
        right += h_T_W
        _ = np.zeros((sil.shape[0], h_T_W))
        sil = np.concatenate([_, sil, _], axis=1)
    sil = sil[:, left:right]
    
    # ########### RGB ###########
    # Get the top and bottom point
    rgb = rgb[y_top:y_btm + 1, :]
    # resize
    rgb = (cv2.resize(rgb, (_t_w, T_H), interpolation=cv2.INTER_AREA))
    if flag:
        # padding
        if rgb.ndim==3:
            padding = np.zeros((rgb.shape[0], h_T_W, 3))
        else:
            padding = np.zeros((rgb.shape[0], h_T_W))
        # print(padding.shape)
        rgb = np.concatenate([padding, rgb, padding], axis=1)
    rgb = rgb[:, left:right]

    return sil.astype('uint8'), rgb.astype('uint8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CCPG dataset Preprocessing (pretreatment_rgb_silssupport).')
    parser.add_argument('--sil_path', default='', type=str,
                        help='Root path of raw silhouette dataset.')
    parser.add_argument('--rgb_path', default='', type=str,
                        help='Root path of raw RGB dataset.')
    parser.add_argument('--output_path', default='',
                        type=str, help='Output path of pickled dataset.')
    parser.add_argument('--img_size', default=64, type=int, help='Image resizing size. Default 64')
    args = parser.parse_args()

    # RGB_SIZE = (args.img_size, args.img_size)
    if args.img_size == 256:
        T_H = 256
        T_W = 128
    elif args.img_size == 128:
        T_H = 128
        T_W = 88
    elif args.img_size == 64:
        T_H = 64
        T_W = 44
    else:
        raise ValueError('Current img_size is not support!')

    def process_id(_id):
        print('******** Processing {} ********'.format(_id))
        id_dir = os.path.join(args.rgb_path, _id)
        type_list = sorted(os.listdir(id_dir))
        for _type in type_list:
            type_dir = os.path.join(args.rgb_path, _id, _type)
            view_list = sorted(os.listdir(type_dir))
            for _view in view_list:
                _modality = ['Sils_raw', 'RGB_raw']
                ResizeRGBs = []
                ResizeSils = []
                for img_file in sorted(os.listdir(os.path.join(args.rgb_path, _id, _type, _view, _modality[1]))):
                    # input path
                    sil_path = os.path.join(args.sil_path, _id, _type, _view, _modality[0], img_file.replace('.jpg', '.png'))
                    img_path = os.path.join(args.rgb_path, _id, _type, _view, _modality[1], img_file)

                    # rgb input
                    rgb = cv2.imread(img_path)
                    I_H, I_W, _ = rgb.shape

                    # sil input
                    sil = cv2.imread(sil_path, cv2.IMREAD_GRAYSCALE)
                    sil = cv2.resize(sil, (I_W, I_H), interpolation=cv2.INTER_AREA)
                    # 01-ResizeSils
                    ResizeSil = cv2.resize(sil, (T_W,T_H), interpolation=cv2.INTER_AREA)
                    
                    if T_H == 128:
                        if ResizeSil.sum() <= 240000:
                            logging.warning(f' {sil_path} has no data, {ResizeSil.sum()}.')
                            continue
                    elif T_H == 64:
                        if ResizeSil.sum() <= 60000:
                            logging.warning(f'{sil_path} has no data, {ResizeSil.sum()}.')
                            continue
                    else:
                        raise ValueError('Wrong T_H!')

                    # 00-ResizeRGB
                    ResizeRGB = np.transpose(cv2.cvtColor(cv2.resize(rgb, (T_W,T_H)), cv2.COLOR_BGR2RGB), (2, 0, 1))
                    
                    ResizeRGBs.append(ResizeRGB.astype('uint8'))
                    ResizeSils.append(ResizeSil.astype('uint8'))

                if len(ResizeSils) > 0:
                    output_path = os.path.join(args.output_path, _id, _type, _view)
                    os.makedirs(output_path, exist_ok=True)
                    pickle.dump(np.asarray(ResizeRGBs), open(os.path.join(
                        output_path, "00-"+_view+"-ResizeRGBs.pkl"), "wb"))
                    pickle.dump(np.asarray(ResizeSils), open(os.path.join(
                        output_path, "01-"+_view+"-ResizeSils.pkl"), "wb"))
                else:
                    print("No imgs Found: " +
                        os.path.join(args.rgb_path, _id, _type, _view))
                    continue

    id_list = sorted(os.listdir(args.rgb_path))
    # for _id in id_list:
    #     process_id(_id)
    from multiprocessing import Pool
    pool = Pool()
    pool.map(process_id, id_list)
    pool.close()
    pool.join()