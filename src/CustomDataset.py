# Python file for getting 

import os
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.utils.data as data
from PIL import Image
import glob
import json
import requests
from multiprocessing import Pool
import time
import shutil
import csv

# classes are 1-indexed, with the 0th index reserved for the background
CLASSES = {
    "dotav2": ("plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court", "ground-track-field", 
               "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter", "roundabout", "soccer-ball-field", "swimming-pool"),
    "voc": ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", 
            "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"),
    "visdrone": ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"),
    "african-wildlife": ("buffalo", "elephant", "rhino", "zebra"),
    "tree-tops": ("tree"),
    "oil-storage": ("oil-storage-tank")
}

MODELS = {"yolov26", "faster-rcnn", "rt-detr"}

CLASS_DIMENSIONS = {
    "dotav2": (),
    "voc": (471, 384),
    "visdrone": (),
    "african-wildlife": (555, 810),
    "tree-tops": (512, 512),
    "oil-storage": (2560, 2560)
}

# dataset notations after being formatted by CustomDatasets (ALL IN PIXEL COORDINATES)
    # dotav2 format: 8-value/4-coord OBB (x1, y1, x2, y2, x3, y3, x4, y4, class_name, difficult (skip if 1))
    # voc format: xxyy hbb (x_min, x_max, y_min, y_max, class)
    # visdrone format: xywh hbb (x_min, y_min, width, height, score (skip if score is 0), class, truncation, occlusion)
        # if using the .ndjson method, uses xxyy hbb (x_min, x_max, y_min, y_max, class)
    # african-wildlife format: xxyy hbb (x_min, x_max, y_min, y_max, class)
    # tree-tops format: xyxy hbb (x_min, y_min, x_max, y_max) (tree class will be 1, which should be all of them)
    # oil-storage format: xxyy hbb (x_min, x_max, y_min, y_max, class (all should be 1))
# turn these all into datasets with specific hbbs depending on the model used, corresponding class labels, and their corresponding rgb images in a [3, H, W] format

# hbb format
    # yolo: accepts normalized (0.0-1.0) [x_center y_center width height]
    # rt-detr: accepts normalized (0.0-1.0) [x_center y_center width height]
    # faster r-cnn: accepts absolute pixels (0-255) [x_min, y_min, x_max, y_max]
class CustomDataset(data.Dataset):
    def __init__(self, dir_name, dataset_name, model_name, split, transform):
        if model_name not in MODELS:
            raise ValueError(f"This dataset only supports models {MODELS}, not {model_name}. Choose from {MODELS} in future runs.")
        
        self.split = split
        self.transform = transform
        classes = CLASSES[dataset_name] if model_name != "faster-rcnn" else ("background", *CLASSES[dataset_name])
        self.class_dict = {elem: i for i, elem in enumerate(classes)}
        self.features, self.targets = self.load_data_in_memory(dir_name, dataset_name, model_name)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]

    def get_img_tensors_in_parallel(self, img_paths):
        img_tensors = []
        summed_height = 0
        summed_width = 0

        for img_path in img_paths:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transforms.ToTensor()(img)
            img_tensors.append(img_tensor)

            summed_height += img_tensor.shape[1]
            summed_width += img_tensor.shape[2]

        return img_tensors, summed_height, summed_width

    def load_data_in_memory(self, dir_name, dataset_name, model_name):
        img_paths, ann_paths = self.get_file_paths(dir_name, dataset_name)
        img_tensors, ann_targets = [], []

        cpus = os.cpu_count()
        print(len(img_paths))
        with Pool(processes=cpus) as pool:
            args_list = []
            front, back = 0, len(img_paths) // cpus
            for i in range(cpus):
                args_list.append(img_paths[front:back])

                front = back
                back = front + len(img_paths) // cpus if i < cpus - 2 else len(img_paths)
            
            results = pool.map(self.get_img_tensors_in_parallel, args_list)
            print("Got result!")
            
            avg_height = 0
            avg_width = 0
            for tensor_group, summed_height, summed_width in results:
                avg_height += summed_height
                avg_width += summed_width
                img_tensors += tensor_group
            
            avg_height /= len(img_tensors)
            avg_width /= len(img_tensors)
            print(dataset_name, avg_height, avg_width)

            print("tensors collected")

        for ann_idx, ann_path in enumerate(ann_paths):
            target = {}
            boxes, labels = [], []
            img_h, img_w = img_tensors[ann_idx].shape[0], img_tensors[ann_idx].shape[1]

            with open(ann_path, "r") as ann_file:
                for line in ann_file:
                    # consider dataset's notation
                    # transform into desired model's hbb notation

                    ann = line.strip().split("," if dataset_name == "visdrone" else " ")
                    if (dataset_name == "dotav2" and int(ann[-1]) == 1) or (dataset_name == "visdrone" and int(ann[0]) == 0):
                        continue
                    x_min, x_max, y_min, y_max, width, height, c = self.get_bbox_stats(ann, dataset_name, model_name)
                    hbb = [x_min, y_min, x_max, y_max] if model_name == "faster-rcnn" else [(x_min + width / 2) / img_w, 
                                                                                            (y_min + height / 2) / img_h, 
                                                                                            width / img_w, 
                                                                                            height / img_h]
                    boxes.append(hbb)
                    labels.append(c)    

            target["boxes"] = torch.tensor(boxes, dtype=torch.float32)
            target["labels"] = torch.tensor(labels, dtype=torch.int64)
            ann_targets.append(target)

        return img_tensors, ann_targets

    def get_bbox_stats(self, hbb_arr, dataset_name, model_name):
        match dataset_name:
            case "african-wildlife":
                x_min, x_max, y_min, y_max = int(hbb_arr[0]), int(hbb_arr[1]), int(hbb_arr[2]), int(hbb_arr[3])
                c = int(hbb_arr[4])
            case "dotav2":
                x1, y1, x2, y2, x3, y3, x4, y4 = [int(hbb_arr[i]) for i in range(8)]
                x_min, x_max, y_min, y_max = min(x1, x2, x3, x4), max(x1, x2, x3, x4), min(y1, y2, y3, y4), max(y1, y2, y3, y4)
                c = self.class_dict[hbb_arr[8]]
            case "oil-storage":
                x_min, x_max, y_min, y_max = int(hbb_arr[0]), int(hbb_arr[1]), int(hbb_arr[2]), int(hbb_arr[3])
                c = int(hbb_arr[4])
            case "tree-tops":
                x_min, x_max, y_min, y_max = int(hbb_arr[0]), int(hbb_arr[2]), int(hbb_arr[1]), int(hbb_arr[3])
                c = 0
            case "visdrone":
                x_min, y_min, width, height = int(hbb_arr[0]), int(hbb_arr[1]), int(hbb_arr[2]), int(hbb_arr[3])
                c = int(hbb_arr[5])
                return x_min, x_min + width, y_min, y_min + height, width, height, (c if model_name != "faster-rcnn" else c + 1)
            case "voc":
                x_min, x_max, y_min, y_max = int(hbb_arr[0]), int(hbb_arr[1]), int(hbb_arr[2]), int(hbb_arr[3])
                c = int(hbb_arr[4])

        width, height = x_max - x_min, y_max - y_min
        return x_min, x_max, y_min, y_max, width, height, (c if model_name != "faster-rcnn" else c + 1)

    def get_file_paths(self, dir_name, dataset_name):
        img_extension_dict = {
            "dotav2": ".png",
            "voc": ".jpg",
            "visdrone": ".jpg",
            "african-wildlife": ".jpg",
            "tree-tops": ".png",
            "oil-storage": ".jpg",
        }
        split_annotations_dir = os.path.join(dir_name, "annotations")
        split_imgs_dir = os.path.join(dir_name, "images")

        names = [name[:-4] for name in glob.glob("*.txt", root_dir=split_annotations_dir)]
        ann_paths = [os.path.join(split_annotations_dir, name + ".txt") for name in names]
        img_paths = [os.path.join(split_imgs_dir, name + img_extension_dict[dataset_name]) for name in names]

        return img_paths, ann_paths

class CustomResizingCollate():
    def __init__(self, dataset_name, model_name):
        pass


class CustomDatasets():
    def __init__(self, dir_name, dataset_name, model_name, transform=None, override=False, train_dir=None, val_dir=None, test_dir=None):
        train_dir, val_dir, test_dir = self.prepare_dataset(dir_name, 
                                                            dataset_name, 
                                                            override, 
                                                            train_dir=train_dir, 
                                                            val_dir=val_dir,
                                                            test_dir=test_dir)
        
        self.train_dataset = CustomDataset(train_dir, dataset_name, model_name, "train", transform)
        self.val_dataset = CustomDataset(val_dir, dataset_name, model_name, "val", transform)
        self.test_dataset = CustomDataset(test_dir, dataset_name, model_name, "test", transform)

    def get_file_chunks(self, f_dir, chunk_size=50, args=[]):
        chunk = []

        with open(f_dir, "r", encoding="utf-8") as f:
            for line in f:
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
                
                chunk.append((line, *args))
            yield chunk

    def voc_make_imgs_and_anns(self, chunk):
        for c in chunk:
            cleaned_line = c[0].strip()
            dataset_name = c[1]
            wout_file = c[2]
            override = c[3]

            if len(cleaned_line) > 0:
                json_data = json.loads(cleaned_line)
                if json_data["type"] != "image":
                    continue
                
                f_name = json_data["file"]
                url = json_data["url"]
                w, h = json_data["width"], json_data["height"]
                split = json_data["split"]
                boxes = json_data["annotations"]["boxes"]

                # exponential retry 
                tries = 0
                got_img = False
                while tries < 5:
                    response = requests.get(url)
                    if response.status_code == 200:
                        got_img = True
                        break

                    time.sleep(2 ** tries)
                    tries += 1
                if not got_img:
                    response.raise_for_status()

                img_f_name = os.path.join(wout_file, dataset_name, split, "images", f_name)
                ann_f_name = os.path.join(wout_file, dataset_name, split, "annotations", f_name[:-3] + "txt")

                if override or (not override and not os.path.isfile(img_f_name)):
                    with open(img_f_name, "wb") as img_file:
                        img_file.write(response.content)
                if override or (not override and not os.path.isfile(ann_f_name)):
                    with open(ann_f_name, "a") as ann_file:
                        ann_file.truncate(0)
                        for box in boxes:
                            b_label = int(box[0])
                            norm_x, norm_y, norm_w, norm_h = box[1], box[2], box[3], box[4]
                            x1 = round((norm_x - norm_w / 2) * w)
                            x2 = round((norm_x + norm_w / 2) * w)
                            y1 = round((norm_y - norm_h / 2) * h)
                            y2 = round((norm_y + norm_h / 2) * h)

                            # annotate in xxyy format
                            ann_file.write(f"{x1} {x2} {y1} {y2} {b_label}\n")

        return len(chunk)

    def extract_ultralytics_json(self, file_dir, dataset_name, override=False, verbose=False):
        if not os.path.isfile(file_dir):
            raise ValueError(f"The {dataset_name} dataset must come from a .ndjson file. You can download the file from Ultralytics.")
        
        wout_file = file_dir[:file_dir.rindex("/") + 1]
        train_dir, val_dir, test_dir = self.create_dirs([wout_file, dataset_name], override)

        with Pool(processes=os.cpu_count()) as pool:
            count = 0
            chunk_size = 50
            for curr_chunk_len in pool.imap(self.voc_make_imgs_and_anns, 
                                            self.get_file_chunks(file_dir, chunk_size=chunk_size, args=[dataset_name, wout_file, override])):
                count += curr_chunk_len
                if verbose:
                    print(count)

        return train_dir, val_dir, test_dir

    def get_visdrone_dirs(self, dir_name):
        if not os.path.isdir(dir_name):
            raise ValueError("For the VisDrone dataset, make sure you provide a directory that's the parent of the VisDrone train, validation, and test image/annotation sets.")

        train_dirs = glob.glob("*train/", root_dir=dir_name)
        val_dirs = glob.glob("*val/", root_dir=dir_name)
        test_dirs = glob.glob("*test*/", root_dir=dir_name)

        if len(train_dirs) == 0 or len(val_dirs) == 0 or len(test_dirs) == 0:
            raise ValueError("For the VisDrone dataset, make sure you have the VisDrone train, validation, and test image/annotation sets present in your directory.")
        train_dir = os.path.join(dir_name, train_dirs[0])
        val_dir = os.path.join(dir_name, val_dirs[0])
        test_dir = os.path.join(dir_name, test_dirs[0])

        return train_dir, val_dir, test_dir

    def arrange_tree_tops_data(self, dir_name, img_list_num=0, override=False):
        def copy_files_to_dir(in_dir, out_dir, the_file, override):
            for f in the_file:
                f_clean = f.strip()
                f_name = f_clean[:-4]
                img_path = os.path.join(in_dir, "rgb", f_clean)
                label_path = os.path.join(in_dir, "bbox_txt", f_name + ".txt")
                out_img_path = os.path.join(out_dir, "images", f_clean)
                out_ann_path = os.path.join(out_dir, "annotations", f_name + ".txt")

                if override or (not override and not os.path.isfile(out_img_path)):
                    shutil.copyfile(img_path, out_img_path)
                if override or (not override and not os.path.isfile(out_ann_path)):
                    shutil.copyfile(label_path, out_ann_path)


        if not os.path.isdir(dir_name):
            raise ValueError("For the Tree Tops dataset, make sure you're providing a directory, preferably the cloned github repo it's from.")
        
        train_dir, val_dir, test_dir = self.create_dirs([dir_name[:dir_name.rindex("/")], "tree-tops"], override)
        train_file_names = os.path.join(dir_name, "img_list", str(img_list_num), "train.txt")
        val_file_names = os.path.join(dir_name, "img_list", str(img_list_num), "val.txt")
        test_file_names = os.path.join(dir_name, "img_list", str(img_list_num), "test.txt")

        with open(train_file_names, "r") as train_f: 
            copy_files_to_dir(dir_name, train_dir, train_f, override)
        with open(val_file_names, "r") as val_f: 
            copy_files_to_dir(dir_name, val_dir, val_f, override)
        with open(test_file_names, "r") as test_f: 
            copy_files_to_dir(dir_name, test_dir, test_f, override)

        return train_dir, val_dir, test_dir

    def create_dirs(self, dir_args, override):
        train_img_dir = os.path.join(*dir_args, "train", "images")
        train_ann_dir = os.path.join(*dir_args, "train", "annotations")
        val_img_dir = os.path.join(*dir_args, "val", "images")
        val_ann_dir = os.path.join(*dir_args, "val", "annotations")
        test_img_dir = os.path.join(*dir_args, "test", "images")
        test_ann_dir = os.path.join(*dir_args, "test", "annotations")

        all_dirs = [train_img_dir, train_ann_dir, val_img_dir, val_ann_dir, test_img_dir, test_ann_dir]
        for d in all_dirs:
            try:
                os.makedirs(d, exist_ok=override)
            except FileExistsError:
                pass
            except Exception as ex:
                raise ex

        # try:
        #     os.makedirs(train_img_dir, exist_ok=override)
        # except FileExistsError:

        #     os.makedirs(train_ann_dir, exist_ok=override)
        #     os.makedirs(val_img_dir, exist_ok=override)
        #     os.makedirs(val_ann_dir, exist_ok=override)
        #     os.makedirs(test_img_dir, exist_ok=override)
        #     os.makedirs(test_ann_dir, exist_ok=override)

        return os.path.join(*dir_args, "train"), os.path.join(*dir_args, "val"), os.path.join(*dir_args, "test")

    def arrange_oil_storage_data(self, dir_name, class_dict, train_perc=0.6, val_perc=0.1, test_perc=0.3, seed=0, override=False):
        def copy_files_to_dir(in_dir, out_dir, imgs, override):
            for img in imgs:
                if override or (not override and not os.path.isfile(os.path.join(out_dir, "images", img))):
                    shutil.copyfile(os.path.join(in_dir, "images", img), os.path.join(out_dir, "images", img))

        if not os.path.isdir(dir_name):
            raise ValueError("For the Oil Storage dataset, make sure you're providing a directory, preferably the unzipped folder from the Airbus's Oil Storage dataset on Kaggle.")
        if train_perc < 0 or val_perc < 0 or test_perc < 0:
            raise ValueError("Make sure all of your training, validation, and testing distributions are above 0!")
        elif train_perc + val_perc + test_perc != 1.0:
            raise ValueError("Make sure your assigned training, validation, and testing splits add up to 100%! No more, no less.")

        train_dir, val_dir, test_dir = self.create_dirs([dir_name[:dir_name.rindex("/")], "oil-storage"], override)
        
        images = np.array(glob.glob("*.jpg", root_dir=os.path.join(dir_name, "images")))
        annotation_file = os.path.join(dir_name, "annotations.csv")
        rng = np.random.default_rng(seed)
        indices = np.arange(len(images))
        mask = np.ones(len(images), dtype=bool)

        train_indices = rng.choice(indices, size=round(train_perc * len(images)), replace=False)
        mask[train_indices] = False
        indices_cpy = indices[mask]
        val_indices = rng.choice(indices_cpy, size=round(val_perc * len(images)), replace=False)
        mask[val_indices] = False
        indices_cpy = indices[mask]
        test_indices = rng.choice(indices_cpy, size=round(test_perc * len(images)), replace=False)

        train_images, val_images, test_images = set(images[train_indices]), set(images[val_indices]), set(images[test_indices])
        copy_files_to_dir(dir_name, train_dir, train_images, override)
        copy_files_to_dir(dir_name, val_dir, val_images, override)
        copy_files_to_dir(dir_name, test_dir, test_images, override)
                
        count = 0
        with open(annotation_file, "r") as ann_file:
            reader = csv.reader(ann_file)
            next(reader) # skip first line
            
            for line in reader:
                if count == 0:
                    count += 1
                    continue

                name, c, hbb = line[0], line[1], line[2][1:-1].split(", ")
                img_file = name + ".jpg"
                if img_file in train_images:
                    split_dir = train_dir
                elif img_file in val_images:
                    split_dir = val_dir
                elif img_file in test_images:
                    split_dir = test_dir
                else:
                    continue

                new_ann_file = os.path.join(split_dir, "annotations", name + ".txt")
                if not override and os.path.isfile(new_ann_file):
                    continue

                with open(new_ann_file, "a", encoding="utf-8") as new_ann:
                    new_ann.truncate(0)
                    new_ann.write(f"{hbb[0]} {hbb[2]} {hbb[1]} {hbb[3]} {class_dict[c]}\n") # xxyy format 

                count += 1

        return train_dir, val_dir, test_dir

    def arrange_dotav2_data(self, dir_name, train_split_perc=0.8, seed=0, override=False):
        # remove don't consider any HBB annotations that don't have a corresponding image
        def remove_elems_not_present(ann_names, c_names):
            i = 0
            while i < len(ann_names):
                ann_name = ann_names[i][:-4]
                if ann_name not in c_names:
                    del ann_names[i]
                    continue

                i += 1

        def copy_over_files(ann_names, out_dir, dir_name, common_names, train_hbb_dir, override):
            for ann_name in ann_names:
                wout_ex = ann_name[:-4]
                full_img_path = os.path.join(dir_name, common_names[wout_ex])
                full_ann_path = os.path.join(train_hbb_dir, ann_name)
                out_img_path = os.path.join(out_dir, "images", wout_ex + ".png")
                out_ann_path = os.path.join(out_dir, "annotations", ann_name)
                
                if override or (not override and not os.path.isfile(out_img_path)):
                    shutil.copyfile(full_img_path, out_img_path)
                if override or (not override and not os.path.isfile(out_ann_path)):
                    shutil.copyfile(full_ann_path, out_ann_path)


        if not os.path.isdir(dir_name):
            raise ValueError("For the DOTAv2 dataset, make sure you're providing a directory, preferably the downloaded DOTAv2 dataset untouched after unzipping all of it.")

        train_dir, val_dir, test_dir = self.create_dirs([dir_name[:dir_name.rindex("/")], "dotav2"], override)
        
        hbb_dirs = glob.glob("*hbb*/", root_dir=dir_name)
        train_hbb_dir, val_hbb_dir, test_hbb_dir = None, None, None
        split_train = False
        for d in hbb_dirs:
            if "train" in d:
                train_hbb_dir = os.path.join(dir_name, d)
            elif "val" in d:
                val_hbb_dir = os.path.join(dir_name, d)
            elif "test" in d:
                test_hbb_dir = os.path.join(dir_name, d)
        if test_hbb_dir is None:
            test_hbb_dir = val_hbb_dir[:]
            val_hbb_dir = train_hbb_dir[:]
            split_train = True
        elif train_hbb_dir is None or val_hbb_dir is None:
            raise ValueError("Make sure your DOTAv2 dataset has training and validation HBB annotations. If they are there, rename their directories to contain \"train\" or \"val\".")

        img_names = glob.glob("**/*.png", root_dir=dir_name, recursive=True)
        common_names = {img_name[img_name.rindex("/") + 1:-4]: img_name for img_name in img_names}
        train_ann_names, test_ann_names = glob.glob("*.txt", root_dir=train_hbb_dir), glob.glob("*.txt", root_dir=test_hbb_dir)
        remove_elems_not_present(train_ann_names, common_names)
        remove_elems_not_present(test_ann_names, common_names)
        if not split_train:
            val_ann_names = glob.glob("*.txt", root_dir=val_hbb_dir)
            remove_elems_not_present(val_ann_names, common_names)
        else:
            rng = np.random.default_rng(seed)
            indices = np.arange(len(train_ann_names))
            mask = np.ones(len(train_ann_names), dtype=bool)

            train_indices = rng.choice(indices, size=round(train_split_perc * len(train_ann_names)), replace=False)
            mask[train_indices] = False
            val_indices = indices[mask]
            val_ann_names = [train_ann_names[idx] for idx in val_indices]
            train_ann_names = [train_ann_names[idx] for idx in train_indices]

        copy_over_files(train_ann_names, train_dir, dir_name, common_names, train_hbb_dir)
        copy_over_files(val_ann_names, val_dir, dir_name, common_names, val_hbb_dir)
        copy_over_files(test_ann_names, test_dir, dir_name, common_names, test_hbb_dir)

        return train_dir, val_dir, test_dir

    # start the process of turning files in a given dataset into a formatted train, val, and test directories
    # routes them, not actually doing the file/directory creation
    def prepare_dataset(self, dir_name, dataset_name, override, train_dir=None, val_dir=None, test_dir=None):
        if dataset_name not in CLASSES:
            raise ValueError(f"Dataset {dataset_name} is not supported by this dataset creator. Make sure to select from the following options:\n{CLASSES.keys()}")
        if not ((train_dir is None and val_dir is None and test_dir is None) or (train_dir and val_dir and test_dir)):
            raise ValueError("If providing specific dataset splits, make sure to give directories for training, validation, and testing splits.\nIf you don't have all three, run this again but without assigning values to train_dir, val_dir, and test_dir")
        elif train_dir and val_dir and test_dir:
            return train_dir, val_dir, test_dir

        the_classes = [CLASSES[dataset_name]] if type(CLASSES[dataset_name]) != tuple else CLASSES[dataset_name]
        class_dict = {elem: i for i, elem in enumerate(the_classes)}

        train_dir, val_dir, test_dir = "", "", ""

        match dataset_name:
            case "african-wildlife":
                train_dir, val_dir, test_dir = self.extract_ultralytics_json(dir_name, dataset_name, override=override)
            case "dotav2":
                train_dir, val_dir, test_dir = self.arrange_dotav2_data(dir_name, override=override)
            case "oil-storage":
                train_dir, val_dir, test_dir = self.arrange_oil_storage_data(dir_name, class_dict, override=override)
            case "tree-tops":
                train_dir, val_dir, test_dir = self.arrange_tree_tops_data(dir_name, override=override)
            case "visdrone":
                train_dir, val_dir, test_dir = self.get_visdrone_dirs(dir_name)
                # .ndjson from Ultralytics option (results in > memory for around the same # of annotations and images)
                # train_dir, val_dir, test_dir = self.extract_ultralytics_json(dir_name, dataset_name, override=override)
            case "voc":
                train_dir, val_dir, test_dir = self.extract_ultralytics_json(dir_name, dataset_name, override=override)

        return train_dir, val_dir, test_dir

if __name__ == "__main__":
    # replace directory with where voc.ndjson is on your computer
    # can download the .ndjson file here: https://platform.ultralytics.com/ultralytics/datasets/voc
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/voc.ndjson",
    #                           "voc",
    #                           "faster-rcnn")

    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/voc.ndjson",
    #                           "voc",
    #                           "yolov26",
    #                           train_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/voc/train",
    #                           val_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/voc/val",
    #                           test_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/voc/test")

    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife.ndjson", 
    #                           "african-wildlife",
    #                           "yolov26",
    #                           train_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife/train",
    #                           val_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife/val",
    #                           test_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife/test")

    # replace directory with where african-wildlife.ndjson is on your computer
    # can download the .ndjson file here: https://platform.ultralytics.com/ultralytics/datasets/african-wildlife
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife.ndjson", 
    #                           "african-wildlife",
    #                           "faster-rcnn")

    # replace directory with where your VisDrone2019-DET image/annotation pairings are is on your computer
    # i'm basing them off the ones downloaded here: https://github.com/VisDrone/VisDrone-Dataset 
    # you can also download the .ndjson file of the dataset here https://platform.ultralytics.com/ultralytics/datasets/visdrone and run it with extract_ultralytics_json with the directory to the .ndjson file and "visdrone" as dataset_name
    # directory listed should have directories/folder VisDrone2019-DET-train, VisDrone2019-DET-val, and VisDrone2019-DET-test-dev, all of which shuold have their own annotation and image files 
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/VisDrone2019-DET", "visdrone")
    # datasets = CustomDatasets("/dir/where/visdrone.ndjson", "visdrone")
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/african-wildlife.ndjson", 
    #                           "visdrone",
    #                           "yolov26",
    #                           train_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/VisDrone2019-DET/VisDrone2019-DET-train",
    #                           val_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/VisDrone2019-DET/VisDrone2019-DET-val",
    #                           test_dir="/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/VisDrone2019-DET/VisDrone2019-DET-VisDrone2019-DET-test-dev")

    # replace directory with where your version of the individual_urban_tree_crown_detection dataset is 
    # preferably be the clone/downloaded repo from https://github.com/pedrozamboni/individual_urban_tree_crown_detection
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/individual_urban_tree_crown_detection-main", "tree-tops")

    # replace directory with where your version of the airbus-oil-storage-detection-dataset dataset is 
    # preferably be the downloaded dataset from https://www.kaggle.com/datasets/airbusgeo/airbus-oil-storage-detection-dataset/data?select=annotations.csv
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/airbus oil storage", 
    #                           "oil-storage",
    #                           "faster-rcnn",
    #                           override=True)

    # replace directory with where your version of the dotav2 dataset is 
    # preferably be the downloaded dataset from https://captain-whu.github.io/DOTA/dataset.html (download from google drives, READ INSTRUCTIONS FOR DOTAv2 ON GETTING PROPER IMAGE/ANNOTATION PAIRINGS)
    # datasets = CustomDatasets("/Users/danielburnayev/Desktop/GMU Masters/Semester 1/CS682/Project/dotav2", "dotav2")

