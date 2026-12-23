"""KITTI 2015 dataset with both left and right disparity GT.

Used by the target-domain non-occlusion-mask analysis (Reviewer 3, major 2).
The list file has four columns:
    left_image right_image disp_occ_0 disp_occ_1
"""
import os
import random
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from datasets.data_io import get_transform, read_all_lines


class KITTIDualDataset(Dataset):
    def __init__(self, kitti15_datapath, list_filename, training=False):
        self.datapath = kitti15_datapath
        self.left_filenames, self.right_filenames, self.disp_left, self.disp_right = self.load_path(list_filename)
        self.training = training

    def load_path(self, list_filename):
        lines = read_all_lines(list_filename)
        splits = [line.split() for line in lines]
        left_images = [x[0] for x in splits]
        right_images = [x[1] for x in splits]
        disp_left = [x[2] for x in splits]
        disp_right = [x[3] for x in splits]
        return left_images, right_images, disp_left, disp_right

    def load_image(self, filename):
        return Image.open(filename).convert('RGB')

    def load_disp(self, filename):
        data = Image.open(filename)
        return np.array(data, dtype=np.float32) / 256.

    def __len__(self):
        return len(self.left_filenames)

    def __getitem__(self, index):
        left_img = self.load_image(os.path.join(self.datapath, self.left_filenames[index]))
        right_img = self.load_image(os.path.join(self.datapath, self.right_filenames[index]))
        disparity_left = self.load_disp(os.path.join(self.datapath, self.disp_left[index]))
        disparity_right = self.load_disp(os.path.join(self.datapath, self.disp_right[index]))

        if self.training:
            w, h = left_img.size
            crop_w, crop_h = 576, 288
            x1 = random.randint(0, w - crop_w)
            y1 = random.randint(0, h - crop_h)
            left_img = left_img.crop((x1, y1, x1 + crop_w, y1 + crop_h))
            right_img = right_img.crop((x1, y1, x1 + crop_w, y1 + crop_h))
            disparity_left = disparity_left[y1:y1 + crop_h, x1:x1 + crop_w]
            disparity_right = disparity_right[y1:y1 + crop_h, x1:x1 + crop_w]
            processed = get_transform()
            return {"left": processed(left_img),
                    "right": processed(right_img),
                    "disparity": disparity_left,
                    "disparity_right": disparity_right}

        w, h = left_img.size
        processed = get_transform()
        left_img = processed(left_img).numpy()
        right_img = processed(right_img).numpy()
        top_pad = (32 - h % 32) % 32
        right_pad = (32 - w % 32) % 32
        left_img = np.lib.pad(left_img, ((0, 0), (top_pad, 0), (0, right_pad)),
                              mode='constant', constant_values=0)
        right_img = np.lib.pad(right_img, ((0, 0), (top_pad, 0), (0, right_pad)),
                               mode='constant', constant_values=0)
        disparity_left = np.lib.pad(disparity_left, ((top_pad, 0), (0, right_pad)),
                                    mode='constant', constant_values=0)
        disparity_right = np.lib.pad(disparity_right, ((top_pad, 0), (0, right_pad)),
                                     mode='constant', constant_values=0)
        return {"left": left_img,
                "right": right_img,
                "disparity": disparity_left,
                "disparity_right": disparity_right,
                "top_pad": top_pad,
                "right_pad": right_pad,
                "left_filename": self.left_filenames[index],
                "right_filename": self.right_filenames[index]}
