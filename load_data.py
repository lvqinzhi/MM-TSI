import math
import numpy as np
import torch


def load_x(dataset, target_step):
    print('Reading data')
    if dataset == 'bjmetro':
        data_path = f'./datasets/img_{dataset}_8_102060120_hs12_128.npy'
    else:
        data_path = f'./datasets/img_{dataset}_8_5103060_hs12_128.npy'
    print('Data directory:', data_path)
    x = np.load(data_path)
    x = x[: len(x) - (target_step - 1), :, :]
    img_resolution = int(math.sqrt(x.shape[2]))
    x = x.reshape((len(x), x.shape[1], img_resolution, img_resolution))
    print('X:', x.shape)
    x = torch.from_numpy(x)
    return x


def load_y(dataset, history_step, target_step):
    print('Reading target')
    target_path = f'./datasets/y_{dataset}_hs{history_step}_ts{target_step}.npy'
    print('Target directory:', target_path)
    y = np.load(target_path)
    print('Y:', y.shape)
    y = torch.from_numpy(y)
    return y


def load_ts(dataset, history_step, target_step):
    print('Reading time-series')
    ts_path = f'./datasets/ts_{dataset}_hs{history_step}_ts{target_step}.npy'
    print('Time-series directory:', ts_path)
    ts = np.load(ts_path)
    print('Time-series:', ts.shape)
    ts = torch.from_numpy(ts)
    return ts


def load_te(dataset, history_step, target_step):
    print('Reading TE')
    te_path = f'./datasets/te_{dataset}.npy'
    print('TE directory:', te_path)
    te_origin = np.load(te_path)
    te = []
    if history_step > 12:
        padding = np.zeros((history_step - 12, 2))
        te_origin = np.concatenate([padding, te_origin], axis=0)
    for i in range(history_step, te_origin.shape[0] - target_step + 1):
        ste_temp = [te_origin[i - history_step: i, :], te_origin[i: i + target_step, :]]
        ste_temp = np.concatenate(ste_temp)
        te.append(ste_temp)
    te = np.array(te)
    print('TE:', te.shape)
    te = torch.from_numpy(te)
    return te


def load_dataset(dataset, history_step, target_step):
    print('Dataset:', dataset)
    print('History step:', history_step)
    print('Predict step:', target_step)
    if dataset == 'XMBRT':
        x = load_x('xmbrt', target_step)
        y = load_y('xmbrt', history_step, target_step)
        ts = load_ts('xmbrt', history_step, target_step)
        te = load_te('xmbrt', history_step, target_step)
    elif dataset == 'HZMetro':
        x = load_x('hzmetro', target_step)
        y = load_y('hzmetro', history_step, target_step)
        ts = load_ts('hzmetro', history_step, target_step)
        te = load_te('hzmetro', history_step, target_step)
    elif dataset == 'BJMetro':
        x = load_x('bjmetro', target_step)
        y = load_y('bjmetro', history_step, target_step)
        ts = load_ts('bjmetro', history_step, target_step)
        te = load_te('bjmetro', history_step, target_step)
    else:
        x, y, ts, te = None, None, None, None
    return x, y, ts, te


# load_dataset('XMBRT', 12, 12)
# load_dataset('HZMetro', 12, 12)
# load_dataset('BJMetro', 12, 12)
