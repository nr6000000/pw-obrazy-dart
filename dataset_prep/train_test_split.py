import argparse
import glob
import json
import os
from pathlib import Path
import random
import shutil


def main(in_dirs, out_dir):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    os.mkdir(out_path / 'images')

    os.mkdir(out_path / 'images' / 'train')
    os.mkdir(out_path / 'images' / 'test')
    os.mkdir(out_path / 'images' / 'val')

    os.mkdir(out_path / 'labels')

    os.mkdir(out_path / 'labels' / 'train')
    os.mkdir(out_path / 'labels' / 'test')
    os.mkdir(out_path / 'labels' / 'val')

    for in_dir in in_dirs:
        filenames = glob.glob(f'{in_dir}/*.jpg')
        filenames = [Path(file).name for file in filenames]
        random.shuffle(filenames)

        for i, filename in enumerate(filenames):
            if i <= int(len(filenames)*0.8):
                copy_dst = 'train'
            elif i <= int(len(filenames)*0.9):
                copy_dst = 'test'
            else:
                copy_dst = 'val'

            shutil.copyfile(
                Path(in_dir) / filename, 
                out_path / 'images' / copy_dst / filename
            )

            label_filename = filename.replace('.jpg', '.txt')
            shutil.copyfile(
                Path(in_dir.replace('images', 'labels')) / label_filename, 
                out_path / 'labels' / copy_dst / label_filename
            )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('in_dirs', nargs='+')
    parser.add_argument('-o', '--out-dir')

    args = parser.parse_args()
    main(args.in_dirs, args.out_dir)
