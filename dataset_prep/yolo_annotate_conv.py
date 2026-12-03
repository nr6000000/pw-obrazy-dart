import argparse
import glob
import json
from pathlib import Path


def create_txt(annotation):
    size_x, size_y = annotation['image_size']

    txt = ''
    for hit in annotation['hits']:
        x, y = hit['image_xy']
        # if abs(x) <= board_size and abs(y) <= board_size:
        #     norm_x = (x+board_size)/(2*board_size)
        #     norm_y = (y+board_size)/(2*board_size)
        norm_x = x / size_x
        norm_y = y / size_y
        txt += f'0 {norm_x} {norm_y} 0.1 0.1 {norm_x} {norm_y} 2\n'
    return txt

def main(image_dir, annot_file, output):
    with open(annot_file) as f:
        annotations = json.load(f)

    out_path = Path(output)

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
