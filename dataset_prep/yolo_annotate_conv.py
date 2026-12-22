import argparse
import glob
import json
from pathlib import Path


def create_txt(annotation):
    size_x, size_y = annotation['image_size']

    board_points = annotation['homography']['calibration_points']
    board_points = {point['name']: point['image_xy'] for point in board_points}
    xs = []
    ys = []
    for point_name in ('outer_double_5_20', 'outer_double_13_6', 'outer_double_17_3', 'outer_double_8_11'):
        x, y = board_points[point_name]
        norm_x = x / size_x
        norm_y = y / size_y
        xs.append(norm_x)
        ys.append(norm_y)
    center = (sum(xs) / len(xs), sum(ys) / len(ys))
    width = max(ys) - min(ys) + 0.1
    height = max(xs) - min(xs) + 0.1
    txt = f'1 {center[0]} {center[1]} {width} {height} 0 0 0 {xs[0]} {ys[0]} 2 {xs[1]} {ys[1]} 2 {xs[2]} {ys[2]} 2 {xs[3]} {ys[3]} 2\n'

    for hit in annotation['hits']:
        x, y = hit['image_xy']
        # if abs(x) <= board_size and abs(y) <= board_size:
        #     norm_x = (x+board_size)/(2*board_size)
        #     norm_y = (y+board_size)/(2*board_size)
        norm_x = x / size_x
        norm_y = y / size_y
        txt += f'0 {norm_x} {norm_y} 0.1 0.1 {norm_x} {norm_y} 2 0 0 0 0 0 0 0 0 0 0 0 0\n'
    return txt

def main(image_dir, annot_file, output):
    with open(annot_file) as f:
        annotations = json.load(f)

    out_path = Path(output)
    out_path.mkdir(parents=True, exist_ok=True)

    outside_mm = 50
    board_size = annotations['schematic_spec']['radii_mm']['board_outer'] + outside_mm

    images = annotations['images']
    images = {Path(key).name: val for key, val in images.items()}

    for file in glob.glob(f'{image_dir}/*.jpg'):
        filename = Path(file).name
        if filename in images:
            txt = create_txt(images[filename])
            out_file_path = (out_path / filename).with_suffix('.txt')
            with open(out_file_path, 'w') as f:
                f.write(txt)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--image-dir')
    parser.add_argument('-a', '--annot-file')
    parser.add_argument('-o', '--output')

    args = parser.parse_args()
    main(args.image_dir, args.annot_file, args.output)
