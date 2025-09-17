import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import os
import warnings
import argparse

warnings.filterwarnings('ignore', category=DeprecationWarning)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='HZMetro', type=str)
parser.add_argument('--num_nodes', default=80, type=int)
parser.add_argument('--history_step', default=12, type=int)
parser.add_argument('--img_width', default=128, type=int)
parser.add_argument('--img_height', default=128, type=int)
parser.add_argument('--fig_width', default=8, type=float)
parser.add_argument('--fig_height', default=8, type=float)
parser.add_argument('--dpi', default=20.2, type=float)
parser.add_argument('--num_scales', default=4, type=int)
parser.add_argument('--time_scales', default=[5, 10, 30, 60], type=list)
args = parser.parse_args()

time_scales_str = ''
for i in range(args.num_scales):
    time_scales_str += str(args.time_scales[i])
img_path = (f'../datasets/HZMetro/img_{args.fig_width}_{time_scales_str}_hs{args.history_step}_'
            f'{args.img_width}/')
max_step = args.history_step * args.time_scales[-1] // 5


def read_files(index):
    df = pd.read_csv(f'./origin_data/HZMetro_5616x80.csv', header=None)
    fn = df.iloc[:, index]
    padding = [0 for _ in range(max_step - args.history_step)]
    fn = np.concatenate([padding, fn], axis=0)
    tid = list(range(0, fn.shape[0]))
    return tid, fn


def main(save_path, index, time_step_id, flow_number):
    def get_60_maximum(data_list):
        max_number = 0
        for i in range(12, len(data_list)):
            temp = 0
            for j in range(i - 12, i):
                temp += data_list[j]
            if temp > max_number:
                max_number = temp
        return int(max_number)

    def get_30_maximum(data_list):
        max_number = 0
        for i in range(6, len(data_list)):
            temp = 0
            for j in range(i - 6, i):
                temp += data_list[j]
            if temp > max_number:
                max_number = temp
        return int(max_number)

    def get_15_maximum(data_list):
        max_number = 0
        for i in range(3, len(data_list)):
            temp = 0
            for j in range(i - 3, i):
                temp += data_list[j]
            if temp > max_number:
                max_number = temp
        return int(max_number)

    def get_10_maximum(data_list):
        max_number = 0
        for i in range(2, len(data_list)):
            temp = 0
            for j in range(i - 2, i):
                temp += data_list[j]
            if temp > max_number:
                max_number = temp
        return int(max_number)

    def get_5_maximum(data_list):
        max_number = 0
        for i in range(1, len(data_list)):
            temp = 0
            for j in range(i - 1, i):
                temp += data_list[j]
            if temp > max_number:
                max_number = temp
        return int(max_number)

    max_passenger_number_60 = get_60_maximum(flow_number)
    max_passenger_number_30 = get_30_maximum(flow_number)
    max_passenger_number_15 = get_15_maximum(flow_number)
    max_passenger_number_10 = get_10_maximum(flow_number)
    max_passenger_number_5 = get_5_maximum(flow_number)
    print('station ' + str(index) + ' max_passenger_number_60: ' + str(max_passenger_number_60))

    def set_axes():
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    def plot_graph(figure_object, figure_index, id_list, number_list, scale_index, ax_index):
        ax = figure_object.add_subplot(args.num_scales, 1, ax_index)
        if scale_index == 5:
            plt.ylim(ymax=max_passenger_number_5 + 25, ymin=0 - 15)
            x_5min, y_5min = ([] for _ in range(2))
            for i in range(figure_index + max_step - args.history_step, figure_index + max_step):
                x_5min.append(int(id_list[i]))
                y_5min.append(int(number_list[i]))
            # print('5min length: ' + str(len(y_5min)))
            # print(y_5min)
            ax.scatter(x_5min, y_5min, c='black', s=15)
        if scale_index == 10:
            plt.ylim(ymax=max_passenger_number_10 + 25, ymin=0 - 15)
            x_10min, y_10min = ([] for _ in range(2))
            for i in range(figure_index + max_step - args.history_step * 2 + 1, figure_index + max_step, 2):
                x_10min.append(int(id_list[i - 1]))
                y_10min.append(int(number_list[i - 1]) + int(number_list[i]))
            # print('10min length: ' +  str(len(y_10min)))
            # print(y_10min)
            ax.scatter(x_10min, y_10min, c='black', s=15)
        if scale_index == 15:
            plt.ylim(ymax=max_passenger_number_15 + 25, ymin=0 - 15)
            x_15min, y_15min = ([] for _ in range(2))
            for i in range(figure_index + max_step - args.history_step * 3 + 1, figure_index + max_step, 3):
                x_15min.append(int(id_list[i - 1]))
                y_15min.append(int(number_list[i - 1]) + int(number_list[i]) + int(number_list[i + 1]))
            # print('15min length: ' + str(len(y_15min)))
            # print(y_15min)
            ax.scatter(x_15min, y_15min, c='black', s=15)
        if scale_index == 30:
            plt.ylim(ymax=max_passenger_number_30 + 25, ymin=0 - 15)
            x_30min, y_30min = ([] for _ in range(2))
            for i in range(figure_index + max_step - args.history_step * 6 + 1, figure_index + max_step, 6):
                x_30min.append(int(id_list[i - 1]))
                y_30min.append(int(number_list[i - 1]) + int(number_list[i]) + int(number_list[i + 1]) +
                               int(number_list[i + 2]) + int(number_list[i + 3]) + int(number_list[i + 4]))
            # print('30min length: ' + str(len(y_30min)))
            # print(y_30min)
            ax.scatter(x_30min, y_30min, c='black', s=15)
        if scale_index == 60:
            plt.ylim(ymax=max_passenger_number_60 + 25, ymin=0 - 15)
            x_60min, y_60min = ([] for _ in range(2))
            for i in range(figure_index + max_step - args.history_step * 12 + 1, figure_index + max_step, 12):
                x_60min.append(int(id_list[i - 1]))
                y_60min.append(int(number_list[i - 1]) + int(number_list[i]) + int(number_list[i + 1]) +
                               int(number_list[i + 2]) + int(number_list[i + 3]) + int(number_list[i + 4]) +
                               int(number_list[i + 5]) + int(number_list[i + 6]) + int(number_list[i + 7]) +
                               int(number_list[i + 8]) + int(number_list[i + 9]) + int(number_list[i + 10]))
            # print('60min length: ' + str(len(y_60min)))
            # print(y_60min)
            ax.scatter(x_60min, y_60min, c='black', s=15)
        set_axes()

    def export_figures():
        print(f'station {index} figure sum: {figure_sum}')
        for f in range(figure_sum):
            print(f'plotting station {index} fig_{f}')
            fig = plt.figure(figsize=(args.fig_width, args.fig_height), dpi=args.dpi)
            ax_idx = 1
            for s in args.time_scales:
                plot_graph(fig, f, time_step_id, flow_number, s, ax_idx)
                ax_idx += 1
            plt.savefig(f'{save_path}{index}/fig_{f}.png', bbox_inches='tight')
            plt.close(fig)

    export_figures()


for i in range(0, args.num_nodes):
    print(img_path)
    isExists = os.path.exists(img_path + str(i))
    if not isExists:
        os.makedirs(img_path + str(i))
        print(f'Create directory {i}')
    time_step, flow = read_files(i)
    figure_sum = len(time_step) - max_step + 1
    main(img_path, i, time_step, flow)
