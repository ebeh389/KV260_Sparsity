import sys
import os
from IPython.core.debugger import set_trace
from IPython.core.interactiveshell import InteractiveShell
InteractiveShell.ast_node_interactivity = "all"
sys_paths = ['./'] # Adding yolov3_pytorch to python paths
for p in sys_paths:
    p = os.path.abspath(p)
    if p not in sys.path:
        sys.path.append(p)

import time
import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets, transforms
from matplotlib import patches, patheffects
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("TkAgg")
print("Pytorch: {}".format(torch.__version__))
from yolov3_pytorch.utils import *
from yolov3_pytorch.yolov3 import *
from yolov3_pytorch.yolov3_tiny import *
imgfile = "./tests/mocks/dog.jpg"
sz = 416
img_org = Image.open(imgfile).convert('RGB')
img_resized = img_org.resize((sz, sz))
img_torch = image2torch(img_resized)
img_org.resize((100,100))
plt.imshow(img_org)
plt.show()


class_names = ['person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'sofa', 'pottedplant', 'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load('./yolov3_tiny_coco_01.h5'))

all_boxes = model.predict_img(img_torch, conf_thresh=0.2)[0]
print(f'number of boxes is {len(all_boxes)}')
plot_img_detections(img_resized, all_boxes, figsize=(8,8), class_names=class_names)
plt.show()
boxes = nms(all_boxes, 0.4)
print(f'number of boxes is {len(boxes)}')

plot_img_detections(img_resized, boxes, figsize=(8,8), class_names=class_names)
plt.show()