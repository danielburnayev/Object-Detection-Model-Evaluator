# Python file for getting 

import os
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.utils.data.Dataset as Dataset
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import gzip

CLASSES = {
    "dotav2": ("plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court", "ground-track-field", 
               "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter", "roundabout", "soccer-ball-field", "swimming-pool"),
    "voc": ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", 
            "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"),
    "visdrone": ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"),
    "african-wildlife": ("buffalo", "elephant", "rhino", "zebra"),
    "tree-tops": ("tree")
    "oil-storage": ("oil-storage-tank")
}

class CustomDataset(Dataset):
    def __init__(self, split, transform):
        self.split = split
        self.transform = transform

        if self.split == 'train':
            X, y = load_mnist('fashion-mnist', kind='train')
            mask = list(range(self.num_training))
            self.X = X[mask].astype(float)
            self.y = y[mask]
        elif self.split == 'val':
            X, y = load_mnist('fashion-mnist', kind='train')
            mask = list(range(self.num_training,
                        self.num_training + self.num_validation))
            self.X = X[mask].astype(float)
            self.y = y[mask]
        elif self.split == 'test':
            X, y = load_mnist('fashion-mnist', kind='t10k')
            mask = list(range(self.num_test))
            self.X = X[mask].astype(float)
            self.y = y[mask]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    @staticmethod
    def load_dataset(d_name, split, ):
        the_classes = CLASSES[d_name]
        class_dict = dict(the_classes)

        

        # ...

        return None
        
