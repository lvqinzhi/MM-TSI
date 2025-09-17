import os
import sys
import gc
import warnings
import time
import math
import torch
from torch import nn, optim
from torch.utils.data import TensorDataset
from tqdm import tqdm
import pynvml
from utils.metrics import evaluate_performance
from utils.random_seed import set_seed
from utils.logger import Logger
from utils.multi_epoch_dataloader import MultiEpochsDataLoader
from load_data import load_dataset
from model_convnext_stban import ConvNeXtSTBAN

set_seed(1)
warnings.filterwarnings('ignore')
save_file_name = time.strftime('%Y%m%d-%H%M%S', time.localtime())
sys.stdout = Logger('./log/' + save_file_name + '.log')
os.mkdir('save/' + save_file_name)
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
device = 'cuda:0'
dataset_name = 'HZMetro'
num_nodes = 80
history_step = 12
target_step = 12
batch_size = 16
num_epochs = 100
learning_rate = 0.001
early_stop_patience = 10
loss = 'Huber'

start_time = time.time()
x, y, ts, te = load_dataset(dataset_name, history_step, target_step)
matrix_width = x.shape[2]
matrix_height = x.shape[3]
train_size = int(len(x) * 0.6)
val_size = int(len(x) * 0.2)
x_train = x[: train_size].type(torch.float)
y_train = y[: train_size].type(torch.float)
ts_train = ts[: train_size].type(torch.float)
te_train = te[: train_size].type(torch.float)
x_val = x[train_size: train_size + val_size].type(torch.float)
y_val = y[train_size: train_size + val_size].type(torch.float)
ts_val = ts[train_size: train_size + val_size].type(torch.float)
te_val = te[train_size: train_size + val_size].type(torch.float)
x_test = x[train_size + val_size:].type(torch.float)
y_test = y[train_size + val_size:].type(torch.float)
ts_test = ts[train_size + val_size:].type(torch.float)
te_test = te[train_size + val_size:].type(torch.float)
mean, std = torch.mean(torch.flatten(ts_train)), torch.std(torch.flatten(ts_train))
print('Mean:', mean, 'Std:', std)
ts_train = (ts_train - mean) / std
ts_val = (ts_val - mean) / std
ts_test = (ts_test - mean) / std
train_dataset = TensorDataset(x_train, y_train, ts_train, te_train)
val_dataset = TensorDataset(x_val, y_val, ts_val, te_val)
test_dataset = TensorDataset(x_test, y_test, ts_test, te_test)
print('Train dataset:', len(train_dataset))
print('Validate dataset:', len(val_dataset))
print('Test dataset:', len(test_dataset))
print('Batch size:', batch_size)
train_loader = MultiEpochsDataLoader(train_dataset, batch_size, shuffle=True)
val_loader = MultiEpochsDataLoader(val_dataset, batch_size)
test_loader = MultiEpochsDataLoader(test_dataset, batch_size)
load_end_time = time.time()
load_time = load_end_time - start_time
print('Load data time: {:.4f}s'.format(load_time))

print('Model: ConvNeXtSTBAN')
model = ConvNeXtSTBAN(num_nodes, predict_length=target_step).float()
model = model.to(device)
optimizer = optim.AdamW(model.parameters(), learning_rate)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)
print('Learning rate:', learning_rate)
print('Loss:', loss)
if loss == 'L1':
    loss_func = nn.L1Loss()
elif loss == 'L2':
    loss_func = nn.MSELoss()
elif loss == 'Huber':
    loss_func = nn.HuberLoss()
else:
    loss_func = None
set_seed(1)

print('>>> Start training...')
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
mean, std = mean.to(device), std.to(device)
best_val_loss = math.inf
best_epoch = 0
early_stop_counter = 0
for epoch in range(num_epochs):
    print('Epoch:', epoch + 1)
    train_target_list = torch.tensor([])
    val_target_list = torch.tensor([])
    train_predict_list = torch.tensor([])
    val_predict_list = torch.tensor([])

    model.train()
    train_start_time = time.time()
    for train_data, train_target, train_ts, train_te in tqdm(train_loader, leave=False):
        train_target_list = torch.cat([train_target_list, train_target])
        train_data = train_data.to(device)
        train_target = train_target.to(device)
        train_ts = train_ts.to(device)
        train_te = train_te.to(device)
        train_predict = model(train_data, train_ts, train_te, mean, std)
        train_predict_list = torch.cat([train_predict_list, train_predict.detach().cpu()])
        train_loss_iter = loss_func(train_predict, train_target)
        optimizer.zero_grad()
        train_loss_iter.backward()
        optimizer.step()
    scheduler.step()
    train_end_time = time.time()
    print('Train time: {:.4f}s'.format(train_end_time - train_start_time))
    train_loss = loss_func(train_target_list, train_predict_list)
    print('Train loss: {:.4f}'.format(train_loss))
    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
    print('Memory used: {:.4f}G'.format(meminfo.used / 1024 ** 3))

    model.eval()
    with torch.no_grad():
        val_start_time = time.time()
        for val_data, val_target, val_ts, val_te in val_loader:
            val_target_list = torch.cat([val_target_list, val_target])
            val_data = val_data.to(device)
            val_ts = val_ts.to(device)
            val_te = val_te.to(device)
            val_predict = model(val_data, val_ts, val_te, mean, std)
            val_predict_list = torch.cat([val_predict_list, val_predict.detach().cpu()])
        val_end_time = time.time()
        print('Validate time: {:.4f}s'.format(val_end_time - val_start_time))
        val_loss = loss_func(val_target_list, val_predict_list)
        print('Validate loss: {:.4f}'.format(val_loss))

    if val_loss < best_val_loss:
        early_stop_counter = 0
        print('Epoch {} validate loss decreases from {:.4f} to {:.4f}'.format(epoch + 1, best_val_loss, val_loss))
        best_val_loss = val_loss
        best_epoch = epoch + 1
        torch.save(model, f'save/{save_file_name}/{best_epoch}.pt')
        print('Train | Validate:')
        mae_train, rmse_train, mmape_train = evaluate_performance(train_target_list.flatten(0, 1),
                                                                  train_predict_list.flatten(0, 1))
        mae_val, rmse_val, mmape_val = evaluate_performance(val_target_list.flatten(0, 1),
                                                            val_predict_list.flatten(0, 1))
        print('MAE: {:.4f} | {:.4f}    RMSE: {:.4f} | {:.4f}    Masked_MAPE: {:.4f}% | {:.4f}%'
              .format(mae_train, mae_val, rmse_train, rmse_val, mmape_train * 100, mmape_val * 100))
    else:
        early_stop_counter += 1
        print('*** Early stop: {} / {}'.format(early_stop_counter, early_stop_patience))
        if early_stop_counter >= early_stop_patience:
            print('*** Early stopped ***')
            break

    gc.collect()
    torch.cuda.empty_cache()

saved_net = torch.load(f'save/{save_file_name}/{best_epoch}.pt', device)
saved_net.eval()
test_target_list = torch.tensor([])
test_predict_list = torch.tensor([])
infer_time_list = []
with torch.no_grad():
    for test_data, test_target, test_ts, test_te in test_loader:
        test_target_list = torch.cat([test_target_list, test_target])
        test_data = test_data.to(device)
        test_ts = test_ts.to(device)
        test_te = test_te.to(device)
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        test_predict = saved_net(test_data, test_ts, test_te, mean, std)
        end_event.record()
        torch.cuda.synchronize()
        infer_time_list.append(start_event.elapsed_time(end_event))
        test_predict_list = torch.cat([test_predict_list, test_predict.detach().cpu()])
    print('Infer time: {:.4f}ms'.format(sum(infer_time_list)))
    print('Infer time per sample: {:.4f}ms'.format(sum(infer_time_list) / len(test_loader)))

print('### Training finished, best epoch: {}'.format(best_epoch))
test_loss = loss_func(test_target_list, test_predict_list)
print('Test loss: {:.4f}'.format(test_loss))
print('Test:')
test_target_list = test_target_list.flatten(0, 1)
test_predict_list = test_predict_list.flatten(0, 1)
for i in range(target_step):
    mae_test_step, rmse_test_step, mmape_test_step = evaluate_performance(test_target_list[:, i],
                                                                          test_predict_list[:, i])
    print('Step: {}    MAE: {:.4f}    RMSE: {:.4f}    Masked_MAPE: {:.4f}%'.format(
        i + 1, mae_test_step, rmse_test_step, mmape_test_step * 100))
mae_test, rmse_test, mmape_test = evaluate_performance(test_target_list, test_predict_list)
print('Average:    MAE: {:.4f}    RMSE: {:.4f}    Masked_MAPE: {:.4f}%'.format(mae_test, rmse_test,
                                                                               mmape_test * 100))

end_time = time.time()
print('Run time: {:.4f}s'.format(end_time - start_time))
print('Save file name:', save_file_name)
print('### Completed ###')
