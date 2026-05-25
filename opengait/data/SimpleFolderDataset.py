import os
import pickle
import os.path as osp
import torch.utils.data as tordata
import json
from utils import get_msg_mgr

import cv2
import numpy as np


class SimpleFolderDataset(tordata.Dataset):
    def __init__(self, seq_path, save_path, data_cfg, training):
        """
            seqs_info: the list with each element indicating 
            a certain gait sequence;
        """
        self.__dataset_parser(seq_path, save_path, data_cfg, training)
        self.cache = data_cfg['cache']
        self.label_list = [seq_info[0] for seq_info in self.seqs_info]
        # self.types_list = [seq_info[1] for seq_info in self.seqs_info]
        # self.views_list = [seq_info[2] for seq_info in self.seqs_info]

        self.label_set = sorted(list(set(self.label_list)))
        # self.types_set = sorted(list(set(self.types_list)))
        # self.views_set = sorted(list(set(self.views_list)))
        self.seqs_data = [None] * len(self)
        self.indices_dict = {label: [] for label in self.label_set}
        for i, seq_info in enumerate(self.seqs_info):
            self.indices_dict[seq_info[0]].append(i)
        if self.cache:
            self.__load_all_data()

    def __len__(self):
        return len(self.seqs_info)

    def __loader__(self, paths):
        paths = sorted(paths)
        data_list = []
        for pth in paths:
            if pth.endswith('.pkl'):
                with open(pth, 'rb') as f:
                    _ = pickle.load(f)
                f.close()
            else:
                raise ValueError('- Loader - just support .pkl !!!')
            data_list.append(_)
        for idx, data in enumerate(data_list):
            if len(data) != len(data_list[0]):
                raise ValueError(
                    'Each input data({}) should have the same length.'.format(paths[idx]))
            if len(data) == 0:
                raise ValueError(
                    'Each input data({}) should have at least one element.'.format(paths[idx]))
        return data_list

    def __getitem__(self, idx):
        if not self.cache:
            data_list = self.__loader__(self.seqs_info[idx][-1])
        elif self.seqs_data[idx] is None:
            data_list = self.__loader__(self.seqs_info[idx][-1])
            self.seqs_data[idx] = data_list
        else:
            data_list = self.seqs_data[idx]
        seq_info = self.seqs_info[idx]
        return data_list, seq_info

    def __load_all_data(self):
        for idx in range(len(self)):
            self.__getitem__(idx)

    def __dataset_parser(self, seq_path, save_path, data_config, training):
        # dataset_root = data_config['dataset_root']
        dataset_root = seq_path
        # label_list = os.listdir(dataset_root)
        label_list = [dataset_root.split('/')[-1]]
        test_set = sorted([label for label in label_list])

        msg_mgr = get_msg_mgr()
        msg_mgr.log_info("-------- Inference for a sequence --------")
        msg_mgr.log_info(dataset_root)

        def cut_img(img):
            T_W = data_config['img_w']
            T_H = data_config['img_h']
            if img.sum() <= 10000:
                # message = 'seq:%s, frame:%s, no data, %d.' % (
                #     '-'.join(seq_info), frame_name, img.sum())
                # warn(message)
                return None
            # Get the top and bottom point
            y = img.sum(axis=1)
            y_top = (y != 0).argmax(axis=0)
            y_btm = (y != 0).cumsum(axis=0).argmax(axis=0)
            img = img[y_top:y_btm + 1, :]
            # As the height of a person is larger than the width,
            # use the height to calculate resize ratio.
            _r = img.shape[1] / img.shape[0]
            _t_w = int(T_H * _r)
            # img = cv2.resize(img, (_t_w, T_H), interpolation=cv2.INTER_CUBIC)
            img = cv2.resize(img, (_t_w, T_H), interpolation=cv2.INTER_AREA)
            # Get the median of x axis and regard it as the x center of the person.
            sum_point = img.sum()
            sum_column = img.sum(axis=0).cumsum()
            x_center = -1
            for i in range(sum_column.size):
                if sum_column[i] > sum_point / 2:
                    x_center = i
                    break
            if x_center < 0:
                # message = 'seq:%s, frame:%s, no center.' % (
                #     '-'.join(seq_info), frame_name)
                # warn(message)
                return None
            h_T_W = int(T_W / 2)
            left = x_center - h_T_W
            right = x_center + h_T_W
            if left <= 0 or right >= img.shape[1]:
                left += h_T_W
                right += h_T_W
                _ = np.zeros((img.shape[0], h_T_W))
                img = np.concatenate([_, img, _], axis=1)
            img = img[:, left:right]
            return img.astype('uint8')
        
        def ipts_pretreatment(seq_path):
            frame_list = os.listdir(seq_path)
            frame_list.sort()
            out_dir = os.path.join(save_path, 'sils-pkl')
            all_imgs = []
            count_frame = 0
            for _frame_name in frame_list:
                frame_path = os.path.join(seq_path, _frame_name)
                img = cv2.imread(frame_path)[:, :, 0]
                img = cut_img(img)
                if img is not None:
                    # Save the cut img
                    all_imgs.append(img)
                    count_frame += 1
            all_imgs = np.asarray(all_imgs)
            if count_frame > 0:
                os.makedirs(out_dir, exist_ok=True)
                all_imgs_pkl = os.path.join(out_dir, '{}.pkl'.format(seq_path.split('/')[-1]))
                pickle.dump(all_imgs, open(all_imgs_pkl, 'wb'))
            return out_dir
        
        # For a certain sequence
        def pretreat_sils_generate_seqs_info_list_single(label_set):
            seqs_info_list = []
            for lab in label_set:
                seq_info = [lab]
                seq_path = dataset_root
                out_dir = seq_path
                # if 'ipts_is_pkl' in data_config.keys():
                #     print('True')
                #     if data_config['ipts_is_pkl']:
                #         print('True')
                #         out_dir = seq_path
                #     else:
                #         out_dir = ipts_pretreatment(seq_path)
                # else:
                #     out_dir = ipts_pretreatment(seq_path)
                # out_dir = ipts_pretreatment(seq_path)
                seq_dirs = sorted(os.listdir(out_dir))
                if seq_dirs != []:
                    seq_dirs = [osp.join(out_dir, dir)
                                for dir in seq_dirs]
                    seqs_info_list.append([*seq_info, seq_dirs])
                else:
                    msg_mgr.log_debug(
                        'Find no .pkl file in %s.' % (lab))

            # msg_mgr.log_info(seqs_info_list)
            return seqs_info_list

        self.seqs_info = pretreat_sils_generate_seqs_info_list_single(test_set)
