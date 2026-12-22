import argparse
import cv2
from matplotlib import pyplot as plt

def plot_yolo_pose_points(image_path, label_path, kpt_shape=(17, 3), radius=4, save_path=None):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    h, w = img.shape[:2]
    num_kpts, kpt_dims = kpt_shape

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        vals = list(map(float, line.strip().split()))
        if not vals:
            continue
        cls_id = int(vals[0])

        # 1. Bounding Box
        cx, cy, bw, bh = vals[1:5]
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"cls {cls_id}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 2. Keypoints only
        kpts_raw = vals[5:]
        for i in range(num_kpts):
            idx = i * kpt_dims
            px = int(kpts_raw[idx] * w)
            py = int(kpts_raw[idx + 1] * h)
            vis = int(kpts_raw[idx + 2]) if kpt_dims == 3 else 2

            if vis > 0:  # Visible (2) or occluded (1)
                color = (255, 0, 0) if vis == 2 else (0, 165, 255)  # Red = visible, Orange = occluded
                cv2.circle(img, (px, py), radius, color, -1)

    if save_path:
        cv2.imwrite(save_path, img)
        print(f"Saved output to {save_path}")
    else:
        # cv2.imshow("Ground Truth Pose Points", img)
        plt.imshow(img)
        plt.show()
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot YOLO pose ground truth keypoints without skeleton.")
    parser.add_argument("-i", "--image", required=True, help="Path to the input image.")
    parser.add_argument("-l", "--label", required=True, help="Path to the YOLO .txt label file.")
    parser.add_argument("-n", "--num-kpts", type=int, default=17, help="Number of keypoints per object (default: 17).")
    parser.add_argument("-d", "--kpt-dims", type=int, choices=[2, 3], default=3,
                        help="Dimensions per keypoint: 2 (x, y) or 3 (x, y, visibility) (default: 3).")
    parser.add_argument("-r", "--radius", type=int, default=10, help="Keypoint circle radius (default: 4).")
    parser.add_argument("-o", "--output", default=None, help="Path to save output image. If omitted, displays it.")

    args = parser.parse_args()
    plot_yolo_pose_points(
        image_path=args.image,
        label_path=args.label,
        kpt_shape=(args.num_kpts, args.kpt_dims),
        radius=args.radius,
        save_path=args.output
    )