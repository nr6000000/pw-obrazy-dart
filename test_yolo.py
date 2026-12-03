import glob
import random
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

# Load a pose model and run inference
model = YOLO("best.pt")
image = random.choices(glob.glob("dataset/images/test/*.jpg"), k=10)
results = model(image)

for i, r in enumerate(results):
    # Plot bounding boxes, skeleton, and keypoints onto a BGR numpy array
    im_array = r.plot()
    im = Image.fromarray(im_array[..., ::-1])  # convert BGR to RGB
    # im.show()
    im.save(f'test-{i}.jpg')
