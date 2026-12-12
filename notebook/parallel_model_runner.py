import argparse
import os
import torch
from ultralytics import YOLO, RTDETR, settings

def get_gpus():
    device = [i for i in range(torch.cuda.device_count())] if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "mps" if torch.backends.mps.is_available() else "cpu"
    return device

def run_ultralytics_model(model_name, data_yaml, train_args=None, val_args=None):
    available_models = {"rt-detr", "yolov26"}
    if model_name not in available_models:
        raise ValueError(f"The model name you provide must be one of the following options: {available_models}")
    if train_args is None or val_args is None:
        raise ValueError("The training and validation arguments passed into the Ultralytics model must both be provided!")

    model = RTDETR("rtdetr-l.pt") if model_name == "rt-detr" else YOLO("yolo26n.pt")
    
    model.train(data=data_yaml, **train_args)
    metrics = model.val(data=data_yaml, **val_args)

def run_models(values: list, 
                select_param: str,
                model_name, 
                data_yaml, 
                train_args=None, 
                val_args=None):

    dataset_name = data_yaml[:data_yaml.rindex(".")]

    for value in values:
        is_tuple = isinstance(value, tuple)
        train_val = value[0] if is_tuple else value
        val_val = value[1] if is_tuple else value

        train_args[select_param] = train_val
        val_args[select_param] = val_val
        train_args["project"] = os.path.join("./runs/", f"{model_name}_train_{dataset_name}_{select_param}_{value}")
        val_args["project"] = os.path.join("./runs/", f"{model_name}_val_{dataset_name}_{select_param}_{value}")

        run_ultralytics_model(model_name, 
                            data_yaml, 
                            train_args=train_args,
                            val_args=val_args)

def get_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--values", nargs="+", type=int, required=True, help="Values for you to test"
    )
    parser.add_argument(
        "--param", nargs="?", required=True, help="Where you want the value to be parameter-wise when plugged into the Ultralytics model"
    )
    parser.add_argument(
        "--model", nargs="?", required=True, help="The model you select", choices=['yolov26', 'rt-detr']
    )
    parser.add_argument(
        "--data_yaml", nargs="?", required=True, help="The .yaml file where all of the data is acquired"
    )

    return parser.parse_args()

if __name__ == "__main__":
    
    device = get_gpus()
    args = get_args()
    runs_dir = "./"

    train_args = {
        "epochs": 50,
        "patience": 25,
        "project": runs_dir, 
        "device": device, 
    }
    val_args = {
        "epochs": 50,
        "patience": 25,
        "project": runs_dir, 
        "device": device, 
    }

    run_models(args.values, 
                args.param,
                args.model,
                args.data_yaml,
                train_args=train_args, 
                val_args=val_args)


