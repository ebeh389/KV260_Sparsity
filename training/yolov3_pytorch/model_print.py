import torch
from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load("./yolov3_tiny_coco_01.h5", map_location="cpu"))
model.eval()

print(model)