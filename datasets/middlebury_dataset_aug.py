import os
import random
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from datasets.data_io import get_transform, read_all_lines, pfm_imread
from datasets.data_utils import SparseFlowAugmentor


class MiddleburyAUGDataset(Dataset):
    def __init__(self, datapath, list_filename, training, crop_size=(480,640)):
        self.datapath = datapath
        self.left_filenames, self.right_filenames, self.disp_filenames, self.maxdisp = self.load_path(list_filename)
        self.training = training
        # self.aug_mid = SparseFlowAugmentor(crop_size=(288,576),min_scale=-2, max_scale=-0.5, spatial_aug_prob=1)
        # self.aug_bst = SparseFlowAugmentor(crop_size=(288,576),min_scale=-2.5, max_scale=-1, spatial_aug_prob=1)
        self.aug = SparseFlowAugmentor(crop_size=crop_size)

    def load_path(self, list_filename):
        lines = read_all_lines(list_filename)
        splits = [line.split() for line in lines]
        left_images = [x[0] for x in splits]
        right_images = [x[1] for x in splits]
        if(len(splits[0])==2):
            disp_images = None
            maxdisp = None
        elif(len(splits[0])==3):
            if (len(splits[0][2])>5):
                disp_images = [x[2] for x in splits]
                maxdisp=None
            else:
                disp_images = None
                maxdisp = [int(x[2]) for x in splits]
        else:
            disp_images = [x[2] for x in splits]
            maxdisp=[int(x[3]) for x in splits]
        return left_images, right_images, disp_images, maxdisp

    def load_image(self, filename):
        return Image.open(filename).convert('RGB')
    
    def load_mask(self, filename):
        data = Image.open(filename).convert('L')
        return np.ascontiguousarray(data, dtype=np.float32)

    def load_disp(self, filename):
        data, scale = pfm_imread(filename)
        data = np.ascontiguousarray(data, dtype=np.float32)
        return data

    def load_disp_np(self, filename):
        # data, scale = pfm_imread(filename)
        data = np.load(filename, allow_pickle=True)
        data = np.ascontiguousarray(data, dtype=np.float32)
        return data

    def __len__(self):
        return len(self.left_filenames)

    def __getitem__(self, index):
        left_img = self.load_image(os.path.join(self.datapath, self.left_filenames[index]))
        right_img = self.load_image(os.path.join(self.datapath, self.right_filenames[index]))

        if self.disp_filenames is not None:
            if self.left_filenames[index].split('/')[0]=='train':
                disparity = self.load_disp_np(os.path.join(self.datapath, self.disp_filenames[index]))
            else:
                disparity = self.load_disp(os.path.join(self.datapath, self.disp_filenames[index]))
        else:
            disparity = None

        if self.training:
            assert disparity is not None

            if self.left_filenames[index].split('/')[1]=='frames_finalpass':
                w, h = left_img.size
                crop_w, crop_h = 640, 480

                x1 = random.randint(0, w - crop_w)
                y1 = random.randint(0, h - crop_h)

                # random crop
                left_img = left_img.crop((x1, y1, x1 + crop_w, y1 + crop_h))
                right_img = right_img.crop((x1, y1, x1 + crop_w, y1 + crop_h))
                disparity = disparity[y1:y1 + crop_h, x1:x1 + crop_w]
            else:
                valid = (disparity>0) & (disparity<512)
                disparity[~valid] = 0
                disparity = np.stack([disparity,np.zeros_like(disparity)], axis=-1)
                
                # if self.left_filenames[index].split('/')[0]=='train':
                #     left_img,right_img,disparity,valid = self.aug_bst(left_img,right_img,disparity,valid)
                # else:
                #     left_img,right_img,disparity,valid = self.aug_mid(left_img,right_img,disparity,valid)
                left_img,right_img,disparity,valid = self.aug(left_img,right_img,disparity,valid)

                disparity = disparity[...,0].astype(np.float32)
                disparity[~valid] = 0

            # to tensor, normalize
            processed = get_transform()
            left_img = processed(left_img)
            right_img = processed(right_img)

            return {"left": left_img,
                    "right": right_img,
                    "disparity": disparity}
        else:
            w, h = left_img.size

            processed = get_transform()
            left_img = processed(left_img).numpy()
            right_img = processed(right_img).numpy()

            top_pad = (32-h%32)%32
            right_pad = (32-w%32)%32

            left_img = np.lib.pad(left_img, ((0, 0), (top_pad, 0), (0, right_pad)), mode='constant', constant_values=0)
            right_img = np.lib.pad(right_img, ((0, 0), (top_pad, 0), (0, right_pad)), mode='constant', constant_values=0)
            
            if disparity is None:
                if self.maxdisp is None:
                    return {"left": left_img,
                            "right": right_img,
                            "top_pad": top_pad,
                            "right_pad": right_pad,
                            "left_filename": self.left_filenames[index]}
                else:
                    return {"left": left_img,
                            "right": right_img,
                            "top_pad": top_pad,
                            "right_pad": right_pad,
                            "maxdisp": self.maxdisp[index],
                            "left_filename": self.left_filenames[index]} 
            else:
                assert len(disparity.shape)==2
                disparity = np.lib.pad(disparity, ((top_pad, 0), (0, right_pad)), mode='constant', constant_values=0)

                if self.maxdisp is None:
                    return {"left": left_img,
                            "right": right_img,
                            "disparity": disparity,
                            "top_pad": top_pad,
                            "right_pad": right_pad,
                            "left_filename": self.left_filenames[index]}
                else:
                    return {"left": left_img,
                            "right": right_img,
                            "disparity": disparity,
                            "top_pad": top_pad,
                            "right_pad": right_pad,
                            "maxdisp": self.maxdisp[index],
                            "left_filename": self.left_filenames[index]}