import torch
from ultralytics import YOLO

# torch.set_num_threads(8)
# torch.set_num_interop_threads(2)

model = YOLO("yolo26s-pose.pt")  # or yolo26m-pose.pt / yolov8m-pose.pt

results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=320,
    compile=True,
    device='cpu',
    cache='ram',
    # workers=2,
    # batch=16,
    # freeze=10,
)
