import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet_parts import *
# from .Vision_Transformer import *
# from .Swim_Transformer import *
from torchsummary import *
# from .CrossSwimTransformer import SwimTransformer
# from .Swim_Transformer import SwimTransformer
from .decoder import build_decoder

from .STCNet_all import SwinTransformerSys
from modeling.connect import build_connect
# from .ASPP import ASPP
# from .STCNet_Only_SSA import SwinTransformerSys
# from .STCNet_Only_SMLP import SwinTransformerSys
# from .STCNet_no_any import SwinTransformerSys



class CrossWindowAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CrossWindowAttention, self).__init__()
        self.query = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.key = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.value = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.BN = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        # [batch_size * num_windows, Mh*Mw, total_embed_dim] = [1*1024, 16*16, 32]
        # print(x.shape)
        B, C, H, W = x.shape #  [B, 256, 128, 128]
        query = self.relu(self.BN(self.query(x)))
        key = self.relu(self.BN(self.key(x)))
        value = self.relu(self.BN(self.value(x)))
        cAttn = nn.AdaptiveAvgPool2d((1, 1))(value)
        hAttn = nn.AdaptiveAvgPool2d((H, 1))(query)
        wAttn = nn.AdaptiveAvgPool2d((1, W))(key)
        # print(cAttn.shape)
        # print(hAttn.shape)
        # print(wAttn.shape)
        Attn = self.softmax(torch.matmul(hAttn, wAttn))
        # print(Attn.shape)
        # print(Attn.shape)
        output = Attn + x
        return output


class ResidualBlock(nn.Module):
    # 实现子module: Residual    Block
    def __init__(self, inchannel, outchannel, stride=1, shortcut=None):
        super(ResidualBlock, self).__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannel, outchannel, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outchannel)
        )

        self.right = shortcut

    def forward(self, x):
        out = self.left(x)
        residual = x if self.right is None else self.right(x)
        out += residual
        return F.relu(out)

class Bridge(nn.Module):
    def __init__(self):
        super(Bridge, self).__init__()
        # deepglobe没有dilation=8
        self.layer1 = nn.Sequential(
            # ----------------------------------------------
            nn.Conv2d(512, 512, 3, padding=8, dilation=8),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            # ----------------------------------------------
            nn.Conv2d(512, 256, 3, padding=4, dilation=4),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=2, dilation=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512)
        )
        self.layer2 = nn.Sequential(
            # ----------------------------------------------
            nn.Conv2d(512, 512, 3, padding=8, dilation=8),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(512),
            # ----------------------------------------------
            nn.Conv2d(512, 256, 3, padding=4, dilation=4),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=2, dilation=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 512, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(512)
         )
        self.layer3 = nn.Sequential(
            # ----------------------------------------------
            nn.Conv2d(512, 512, 3, padding=8, dilation=8),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            # ----------------------------------------------
            nn.Conv2d(512, 256, 3, padding=4, dilation=4),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=2, dilation=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 512, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(512)
        )
        self.conv1x1 = nn.Conv2d(512, 512, 1)
        self.bn = nn.BatchNorm2d(512)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.layer1(x) + self.layer2(x) + self.layer3(x)
        x = self.conv1x1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ResNet(nn.Module):
    # 实现主module:ResNet34
    # ResNet34包含多个layer,每个layer又包含多个residual block
    # 用子module实现residual block , 用 _make_layer 函数实现layer
    def __init__(self, num_classes=1000):
        super(ResNet, self).__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )
        # 重复的layer,分别有3,4,6,3个residual block
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)

    def _make_layer(self, inchannel, outchannel, block_num, stride=1):
        # 构建layer,包含多个residual block
        shortcut = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, 1, stride, bias=False),
            nn.BatchNorm2d(outchannel))

        layers = []
        layers.append(ResidualBlock(inchannel, outchannel, stride, shortcut))

        for i in range(1, block_num):
            layers.append(ResidualBlock(outchannel, outchannel))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.pre(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(x)
class CSTNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(CSTNet, self).__init__()
        self.connect = build_connect(num_classes=1, num_neighbor=9, BatchNorm=nn.BatchNorm2d)
        self.inc = DoubleConv(n_channels, 32)
        self.down1 = Down(n_channels, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512)
        # self.up1 = Up(288, 192, bilinear)
        # self.up2 = Up(240, 96, bilinear)
        # self.up3 = Up(120, 48, bilinear)
        # self.up4 = Up(60, 24, bilinear)
        # self.up5 = nn.ConvTranspose2d(in_channels=192, out_channels=64, kernel_size=(2, 2), stride=2)
        # self.up6 = nn.ConvTranspose2d(in_channels=128, out_channels=32, kernel_size=(2, 2), stride=2)
        self.outc = OutConv(32, n_classes)
        # self.bn64 = nn.BatchNorm2d(64)
        # self.bn32 = nn.BatchNorm2d(32)
        # self.bn192 = nn.BatchNorm2d(192)
        # self.relu = nn.ReLU()
        self.transformer1 = SwinTransformerSys(img_size=512,
                               patch_size=2,
                               in_chans=3,
                               num_classes=1,
                               embed_dim=64,
                               depths=[2, 2, 2, 2],
                               num_heads=[3, 6, 12, 24],  # 消融模块 SSA, SMLP and SSA
                               # num_heads=[4, 8, 16, 32],  # 消融模块 SMLP， no SMLP and no SSA
                               window_size=32,
                               mlp_ratio=4,
                               qkv_bias=True,
                               qk_scale=None,
                               drop_rate=0.3,
                               attn_drop_rate=0.3,
                               drop_path_rate=0.3,
                               norm_layer=nn.LayerNorm,
                               ape=False,
                               patch_norm=True,
                               use_checkpoint=False,
                               fused_window_process=False)

        self.relu = nn.ReLU()

        # self.conv1 = nn.ConvTranspose2d(in_channels=192, out_channels=96, kernel_size=(2, 2), stride=2)
        # self.bn96 = nn.BatchNorm2d(96)
        # self.conv2 = nn.ConvTranspose2d(in_channels=192, out_channels=48, kernel_size=(2, 2), stride=2)
        # self.bn48 = nn.BatchNorm2d(48)
        # self.conv3 = nn.ConvTranspose2d(in_channels=96, out_channels=24, kernel_size=(2, 2), stride=2)
        # self.bn24 = nn.BatchNorm2d(24)
        # self.conv4 = nn.ConvTranspose2d(in_channels=384, out_channels=192, kernel_size=(2, 2), stride=2)
        # self.bn192 = nn.BatchNorm2d(192)
        self.conv24 = DoubleConv(32, 32)
        self.conv48 = DoubleConv(64, 64)
        self.conv96 = DoubleConv(128, 128)
        self.conv192 = DoubleConv(256, 256)
        self.conv384 = DoubleConv(512, 512)
        self.up1 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=(2, 2), stride=2, dilation=7, padding=3)
        self.up2 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=(2, 2), stride=2, dilation=5, padding=2)
        self.up3 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(2, 2), stride=2, dilation=3, padding=1)
        self.up4 = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=(2, 2), stride=2)
        # self.up1 = Up(288, 192, bilinear)
        # self.up2 = Up(240, 96, bilinear)
        # self.up3 = Up(120, 48, bilinear)
        # self.up4 = Up(60, 48, bilinear)
        # self.attn24 = CrossWindowAttention(24, 24)
        # self.attn48 = CrossWindowAttention(48, 48)
        # self.attn96 = CrossWindowAttention(96, 96)
        # self.attn192 = CrossWindowAttention(192, 192)
        # self.attn24_1 = CrossWindowAttention(24, 24)
        # self.attn48_1 = CrossWindowAttention(48, 48)
        # self.attn96_1 = CrossWindowAttention(96, 96)
        # self.attn192_1 = CrossWindowAttention(192, 192)
        # self.attn384 = CrossWindowAttention(384, 384)
        # self.attn384_1 = CrossWindowAttention(384, 384)
        # self.attn3 = CrossWindowAttention(3, 3)

        self.pre = nn.Sequential(
            nn.Conv2d(3, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )
        # 重复的layer,分别有3,4,6,3个residual block
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)
        self.brigde = Bridge()
        # self.aspp = ASPP(512, 512)

    def _make_layer(self, inchannel, outchannel, block_num, stride=1):
        # 构建layer,包含多个residual block
        shortcut = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, 1, stride, bias=False),
            nn.BatchNorm2d(outchannel))

        layers = []
        layers.append(ResidualBlock(inchannel, outchannel, stride, shortcut))

        for i in range(1, block_num):
            layers.append(ResidualBlock(outchannel, outchannel))
        return nn.Sequential(*layers)

    def forward(self, x):
        # [24, 256, 256], [48, 128, 128], [96, 64, 64], [192, 32, 32]
        connect, connect_d1 = self.connect(x)
        outlst_1 = self.transformer1(x)
        xx = self.pre(x)
        d1 = self.layer1(xx)
        d2 = self.layer2(d1)
        d3 = self.layer3(d2)
        d4 = self.layer4(d3)
        x1, x2, x3, x4 = outlst_1[0], outlst_1[1], outlst_1[2], outlst_1[3]
        x0 = self.inc(x)
        x1 = x1 + d1  # [24, 256, 256]
        x2 = x2 + d2  # [48, 128, 128]
        x3 = x3 + d3  # [96, 64, 64]
        x4 = x4 + d4  # [192, 32, 32]
        x4 = self.brigde(x4)
        x4 = self.up1(x4)  # [96, 64, 64]
        x5 = x4 + x3  # [96, 64, 64]
        x5 = self.conv192(x5)  # [96, 64, 64]
        x5 = self.up2(x5)  # [48, 128, 128]
        x6 = x5 + x2  # [48, 128, 128]
        x6 = self.conv96(x6)  # [48, 128, 128]
        x6 = self.up3(x6)  # [24, 256, 256]
        x7 = x6 + x1
        x7 = self.conv48(x7)  # [24, 256, 256]
        x8 = self.up4(x7)  # [12, 512, 512]
        x8 = x8 + x0
        logits = self.outc(x8)
        return logits, connect, connect_d1
# if __name__ == '__main__':
#     net = STUNet(n_channels=3, n_classes=1)
#     summary(net, (3, 256, 256))