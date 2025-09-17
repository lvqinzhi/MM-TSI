import PIL.Image as Image
import numpy as np
import argparse
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='HZMetro', type=str)
parser.add_argument('--history_step', default=12, type=int)
parser.add_argument('--fig_width', default=8, type=float)
parser.add_argument('--fig_height', default=8, type=float)
parser.add_argument('--time_scales', default='5103060', type=str)
parser.add_argument('--img_width', default=128, type=int)
parser.add_argument('--img_height', default=128, type=int)
parser.add_argument('--matrix_width', default=128, type=int)
parser.add_argument('--matrix_height', default=128, type=int)
args = parser.parse_args()

if args.dataset == 'XMBRT':
    img_path = (f'../datasets/XMBRT/img_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                f'{args.img_width}/')
    num_times_day = 216
    num_days = 20
    num_nodes = 44
    loaded_path = (f'../datasets/img_xmbrt_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                   f'{args.matrix_width}.npy')
elif args.dataset == 'HZMetro':
    img_path = (f'../datasets/HZMetro/img_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                f'{args.img_width}/')
    num_times_day = 216
    num_days = 26
    num_nodes = 80
    loaded_path = (f'../datasets/img_hzmetro_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                   f'{args.matrix_height}.npy')
elif args.dataset == 'BJMetro':
    img_path = (f'../datasets/BJMetro/img_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                f'{args.img_width}/')
    num_times_day = 108
    num_days = 25
    num_nodes = 276
    loaded_path = (f'../datasets/img_bjmetro_{args.fig_width}_{args.time_scales}_hs{args.history_step}_'
                   f'{args.matrix_height}.npy')
else:
    exit()


def img_to_matrix(img_file, width, height):
    img = Image.open(img_file)
    img = img.resize((width, height))
    image_grey = img.convert("L")
    pixel = image_grey.getdata()
    matrix = np.matrix(pixel, "float16") / 255.0
    return matrix


print(img_path)
print(loaded_path)
num_imgs_node = num_times_day * num_days - args.history_step
matrix_package = []
for img_idx in tqdm(range(num_imgs_node), leave=False):
    node_matrix_package = []
    for node_idx in range(num_nodes):
        matrix_data = img_to_matrix(f'{img_path}{node_idx}/fig_{img_idx}.png', args.matrix_width,
                                    args.matrix_height)
        # print(matrix_data.shape)
        node_matrix_package.append(matrix_data)
    node_matrix_package = np.array(node_matrix_package)
    # print(node_matrix_package.shape)
    node_matrix_package = node_matrix_package.reshape((num_nodes, args.matrix_width * args.matrix_height))
    matrix_package.append(node_matrix_package)
matrix_package = np.array(matrix_package)
print(matrix_package.shape)
np.save(loaded_path, matrix_package)
