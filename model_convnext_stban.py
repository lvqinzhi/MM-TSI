import torch
from torch import nn
from torch import Tensor
from timm.models.layers import DropPath
from typing import List
import torch.nn.functional as F
import math


class ConvNeXtBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, expansion=4, layer_scaler_init_value=1e-6, drop_p=.0):
        super().__init__()
        expanded_features = out_features * expansion
        self.block = nn.Sequential(
            nn.Conv2d(in_features, in_features, kernel_size=7, padding=3, bias=False, groups=in_features),
            nn.GroupNorm(num_groups=1, num_channels=in_features),
            nn.Conv2d(in_features, expanded_features, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(expanded_features, out_features, kernel_size=1)
        )
        self.gamma = nn.Parameter(layer_scaler_init_value * torch.ones(out_features),
                                  requires_grad=True) if layer_scaler_init_value > 0 else None
        self.drop_path = DropPath(drop_p) if drop_p > 0. else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        res = x
        x = self.block(x)
        if self.gamma is not None:
            x = self.gamma[None, ..., None, None] * x
        x = self.drop_path(x)
        x += res
        return x


class ConvNeXtStem(nn.Sequential):
    def __init__(self, in_features: int, stem_features: int):
        super().__init__(
            nn.Sequential(
                nn.Conv2d(in_features, stem_features, kernel_size=4, stride=4),
                nn.GroupNorm(num_groups=1, num_channels=stem_features)
            )
        )


class ConvNeXtEncoder(nn.Module):
    def __init__(self, in_features: int, depths: List[int], widths: List[int], drop_p=.0):
        super().__init__()
        self.stem = ConvNeXtStem(in_features, widths[0])
        drop_probs = [x.item() for x in torch.linspace(0, drop_p, sum(depths))]
        self.stages = nn.ModuleList()
        cur = 0
        for i in range(3):
            stage = nn.Sequential(
                *[ConvNeXtBlock(widths[i], widths[i], drop_p=drop_probs[cur + j]) for j in range(depths[i])],
                nn.GroupNorm(num_groups=1, num_channels=widths[i]),
                nn.Conv2d(widths[i], widths[i + 1], kernel_size=2, stride=2)
            )
            self.stages.append(stage)
            cur += depths[i]
        stage = nn.Sequential(
            *[ConvNeXtBlock(widths[3], widths[3], drop_p=drop_probs[cur + j]) for j in range(depths[3])]
        )
        self.stages.append(stage)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return x


class ConvNeXtHead(nn.Module):
    def __init__(self, in_features: int, num_nodes: int, predict_length: int):
        super().__init__()
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.LayerNorm(in_features)
        )
        self.fc = nn.Linear(in_features, num_nodes * predict_length)
        self.num_nodes = num_nodes
        self.predict_length = predict_length

    def forward(self, x):
        x = self.pool(x)
        x = self.fc(x)
        x = x.view(x.size(0), self.num_nodes, self.predict_length)
        return x


class ConvNeXt(nn.Sequential):
    def __init__(self, num_nodes: int, depths: List, widths: List, predict_length: int):
        super().__init__()
        self.encoder = ConvNeXtEncoder(num_nodes, depths, widths)
        self.head = ConvNeXtHead(widths[-1], num_nodes, predict_length)


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class conv2d_(nn.Module):
    def __init__(self, input_dims, output_dims, kernel_size, stride=(1, 1), padding='SAME', use_bias=True,
                 activation=F.relu, bn_decay=None):
        super(conv2d_, self).__init__()
        self.activation = activation
        if padding == 'SAME':
            self.padding_size = math.ceil(kernel_size)
        else:
            self.padding_size = [0, 0]
        self.conv = nn.Conv2d(input_dims, output_dims, kernel_size, stride=stride, padding=0, bias=use_bias)
        self.batch_norm = nn.BatchNorm2d(output_dims, momentum=bn_decay)
        torch.nn.init.xavier_uniform_(self.conv.weight)

        if use_bias:
            torch.nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        x = x.permute(0, 3, 2, 1)
        x = F.pad(x, ([self.padding_size[1], self.padding_size[1], self.padding_size[0], self.padding_size[0]]))
        x = self.conv(x)
        x = self.batch_norm(x)
        if self.activation is not None:
            x = F.relu_(x)
        return x.permute(0, 3, 2, 1)


class FC(nn.Module):
    def __init__(self, input_dims, units, activations, bn_decay, use_bias=True):
        super(FC, self).__init__()
        if isinstance(units, int):
            units = [units]
            input_dims = [input_dims]
            activations = [activations]
        elif isinstance(units, tuple):
            units = list(units)
            input_dims = list(input_dims)
            activations = list(activations)
        assert type(units) == list
        self.convs = nn.ModuleList(
            [conv2d_(input_dims=input_dim, output_dims=num_unit, kernel_size=[1, 1], stride=[1, 1], padding='VALID',
                     use_bias=use_bias, activation=activation, bn_decay=bn_decay)
             for input_dim, num_unit, activation in zip(input_dims, units, activations)]
        )

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        return x


class STEmbedding(nn.Module):
    def __init__(self, input_dim, D, bn_decay, gpu=1):
        super(STEmbedding, self).__init__()
        self.gpu = gpu
        self.FC_te = FC(input_dims=[input_dim, D], units=[D, D], activations=[F.relu, None], bn_decay=bn_decay)

    def forward(self, SE, TE, T):
        SE = SE.unsqueeze(0).unsqueeze(0)
        dayofweek = torch.empty(TE.shape[0], TE.shape[1], 7)
        timeofday = torch.empty(TE.shape[0], TE.shape[1], T)
        for i in range(TE.shape[0]):
            dayofweek[i] = F.one_hot(TE[..., 0][i].to(torch.int64) % 7, 7)
        for j in range(TE.shape[0]):
            timeofday[j] = F.one_hot(TE[..., 1][j].to(torch.int64) % T, T)
        TE = torch.cat((dayofweek, timeofday), dim=-1)
        TE = TE.unsqueeze(dim=2)
        if self.gpu:
            if self.gpu == 1:
                TE = TE.cuda()
            else:
                TE = TE.to(device)
        TE = self.FC_te(TE)
        del dayofweek, timeofday
        return SE + TE


class MAB(nn.Module):
    def __init__(self, K, d, input_dim, output_dim, bn_decay):
        super(MAB, self).__init__()
        D = K * d
        self.K = K
        self.d = d
        self.FC_q = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_k = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_v = FC(input_dims=input_dim, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC = FC(input_dims=D, units=output_dim, activations=F.relu, bn_decay=bn_decay)

    def forward(self, Q, K, batch_size, type="spatial"):
        query = self.FC_q(Q)
        key = self.FC_k(K)
        value = self.FC_v(K)
        query = torch.cat(torch.split(query, self.K, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.K, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.K, dim=-1), dim=0)
        if type == "temporal":
            query = query.permute(0, 2, 1, 3)
            key = key.permute(0, 2, 1, 3)
            value = value.permute(0, 2, 1, 3)
        attention = torch.matmul(query, key.transpose(2, 3))
        attention /= (self.d ** 0.5)
        attention = F.softmax(attention, dim=-1)
        result = torch.matmul(attention, value)
        if type == "temporal":
            result = result.permute(0, 2, 1, 3)
        result = torch.cat(torch.split(result, batch_size, dim=0), dim=-1)  # orginal K, change to batch_size
        result = self.FC(result)
        return result


class spatialAttention(nn.Module):
    def __init__(self, K, d, num_his, set_dim, bn_decay):
        super(spatialAttention, self).__init__()
        D = K * d
        self.d = d
        self.K = K
        self.num_his = num_his
        self.set_dim = set_dim
        self.I = nn.Parameter(torch.Tensor(1, num_his, set_dim, 2 * D))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(K, d, 2 * D, 2 * D, bn_decay)
        self.mab1 = MAB(K, d, 2 * D, D, bn_decay)

    def forward(self, X, STE):
        batch_size = X.shape[0]
        X = torch.cat((X, STE), dim=-1)
        I = self.I.repeat(X.size(0), 1, 1, 1)
        H = self.mab0(I, X, batch_size, "spatial")
        result = self.mab1(X, H, batch_size, "spatial")
        return result


class temporalAttention(nn.Module):
    def __init__(self, K, d, num_of_vertices, set_dim, bn_decay):
        super(temporalAttention, self).__init__()
        D = K * d
        self.d = d
        self.K = K
        self.num_of_vertices = num_of_vertices
        self.set_dim = set_dim
        self.I = nn.Parameter(torch.Tensor(1, set_dim, self.num_of_vertices, 2 * D))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(K, d, 2 * D, 2 * D, bn_decay)
        self.mab1 = MAB(K, d, 2 * D, D, bn_decay)

    def forward(self, X, STE):
        batch_size = X.shape[0]
        X = torch.cat((X, STE), dim=-1)
        I = self.I.repeat(X.size(0), 1, 1, 1)
        H = self.mab0(I, X, batch_size, "temporal")
        result = self.mab1(X, H, batch_size, "temporal")
        return result


class STAttBlock(nn.Module):
    def __init__(self, K, d, num_his, num_of_vertices, set_dim, bn_decay):
        super(STAttBlock, self).__init__()
        self.spatialAttention = spatialAttention(K, d, num_his, set_dim, bn_decay)
        self.temporalAttention = temporalAttention(K, d, num_of_vertices, set_dim, bn_decay)

    def forward(self, X, STE):
        HS = self.spatialAttention(X, STE)
        HT = self.temporalAttention(X, STE)
        H = HS + HT
        del HS, HT
        return torch.add(X, H)


class transformAttention(nn.Module):
    def __init__(self, K, d, bn_decay):
        super(transformAttention, self).__init__()
        D = K * d
        self.K = K
        self.d = d
        self.FC_q = FC(input_dims=D, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_k = FC(input_dims=D, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC_v = FC(input_dims=D, units=D, activations=F.relu, bn_decay=bn_decay)
        self.FC = FC(input_dims=D, units=D, activations=F.relu, bn_decay=bn_decay)

    def forward(self, X, STE_his, STE_pred):
        batch_size = X.shape[0]
        query = self.FC_q(STE_pred)
        key = self.FC_k(STE_his)
        value = self.FC_v(X)
        query = torch.cat(torch.split(query, self.K, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.K, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.K, dim=-1), dim=0)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 3, 1)
        value = value.permute(0, 2, 1, 3)
        attention = torch.matmul(query, key)
        attention /= (self.d ** 0.5)
        attention = F.softmax(attention, dim=-1)
        X = torch.matmul(attention, value)
        X = X.permute(0, 2, 1, 3)
        X = torch.cat(torch.split(X, batch_size, dim=0), dim=-1)
        X = self.FC(X)
        del query, key, value, attention
        return X


class STBAN(nn.Module):
    def __init__(self, bn_decay=0.1):
        super(STBAN, self).__init__()
        gpu = 1
        L = 3
        K = 16
        d = 8
        in_channels = 1
        out_channels = 1
        self.L = L
        self.K = K
        self.d = d
        D = K * d
        set_dim = 3
        self.num_his = 12
        time_slice_size = 5
        self.input_dim = int(18 * 60 / time_slice_size) + 7
        self.num_pred = 12
        self.num_of_vertices = 80
        self.SE = nn.Parameter(torch.FloatTensor(self.num_of_vertices, D))
        self.STEmbedding = STEmbedding(self.input_dim, D, bn_decay, gpu)
        self.STAttBlock_1 = nn.ModuleList(
            [STAttBlock(K, d, self.num_his, self.num_of_vertices, set_dim, bn_decay) for _ in range(L)]
        )
        self.STAttBlock_2 = nn.ModuleList(
            [STAttBlock(K, d, self.num_pred, self.num_of_vertices, set_dim, bn_decay) for _ in range(L)]
        )
        self.transformAttention = transformAttention(K, d, bn_decay)
        self.FC_1 = FC(input_dims=[in_channels, D], units=[D, D], activations=[F.relu, None], bn_decay=bn_decay)
        self.FC_2 = FC(input_dims=[D, D], units=[D, out_channels], activations=[F.relu, None], bn_decay=bn_decay)

    def forward(self, X, TE):
        X = self.FC_1(X)
        STE = self.STEmbedding(self.SE, TE, self.input_dim - 7)
        STE_his = STE[:, :self.num_his]
        STE_pred = STE[:, self.num_his:]
        for net in self.STAttBlock_1:
            X = net(X, STE_his)
        X = self.transformAttention(X, STE_his, STE_pred)
        for net in self.STAttBlock_2:
            X = net(X, STE_pred)
        pred = self.FC_2(X)
        pred = pred.flatten(2)
        pred = torch.permute(pred, (0, 2, 1))
        return pred


class ConvNeXtSTBAN(nn.Module):
    def __init__(self, num_nodes: int = 1, depths=None, widths=None, predict_length: int = 1):
        super().__init__()
        if widths is None:
            widths = [96, 192, 384, 768]
        if depths is None:
            depths = [3, 3, 9, 3]
        self.conv = ConvNeXt(num_nodes, depths, widths, predict_length)
        self.sta = STBAN()
        self.weight = nn.Parameter(torch.ones(2))

    def forward(self, x_image, x_ts, te, mean, std):
        pred_conv = self.conv(x_image)
        x_ts = x_ts.permute(0, 2, 1)
        x_ts = x_ts.view(x_ts.size(0), x_ts.size(1), x_ts.size(2), 1)
        pred_sta = self.sta(x_ts, te)
        pred_sta = pred_sta * std + mean
        w1 = torch.exp(self.weight[0]) / torch.sum(torch.exp(self.weight))
        w2 = torch.exp(self.weight[1]) / torch.sum(torch.exp(self.weight))
        return pred_conv * w1 + pred_sta * w2
