""" Parts of the U-Net model """
"""https://github.com/milesial/Pytorch-UNet/blob/master/unet/unet_parts.py"""

import torch
import torch.nn as nn
import torch.nn.functional as F



# class DoubleConv(nn.Module):
#     """(convolution => [BN] => ReLU) * 2"""
#
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.double_conv = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )
#
#     def forward(self, x):
#         return self.double_conv(x)


class CrossWindowAttention(nn.Module):
    def __init__(self, in_channels):
        super(CrossWindowAttention, self).__init__()
        self.query = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(1, 1))
        self.key = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(1, 1))
        self.value = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.cAttn = nn.AdaptiveAvgPool2d((1, 1))
        self.hAttn = nn.AdaptiveAvgPool2d((512, 1))
        self.wHttn = nn.AdaptiveAvgPool2d((1, 512))

    def forward(self, x):
        # [batch_size * num_windows, Mh*Mw, total_embed_dim] = [1*1024, 16*16, 64]
        # B_, N, C = x.shape
        # x = x.view(-1, C, int((B_*N)**0.5), int((B_*N)**0.5))
        # print("x.shape", x.shape)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        cAttn = self.cAttn(key)
        hAttn = self.hAttn(query)
        wAttn = self.wHttn(value)
        # Attn = self.softmax(torch.matmul(hAttn, torch.transpose(wAttn, dim0=3, dim1=2))) * cAttn
        # Attn = self.softmax(torch.matmul(wAttn, hAttn)) * cAttn
        Attn = self.softmax(torch.matmul(wAttn, hAttn)) * cAttn
        # output = Attn + x
        return Attn

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # self.BN = nn.BatchNorm2d(out_channels)
        # self.relu = nn.ReLU()
        # self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        # self.conv2 = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        # self.conv3 = nn.Conv3d(in_channels, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        # self.conv4 = nn.Conv3d(out_channels, out_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        # self.conv5 = nn.Conv3d(out_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        # self.conv6 = nn.Conv3d(out_channels, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        # self.CrossAttention = CrossAttention(in_channels)
        # self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)
        # self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=5, padding=2)
        # ---------------------------------------------------------------------------------------------------
        # self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        # self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        # self.conv4 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        # self.conv5 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        # self.conv6 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        # -----------------------------------------------------------------------------------------------------
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.attn = CrossWindowAttention(in_channels)
        # ---------------------------------------------------------------------------------------------------
        self.hattn = nn.Conv2d(in_channels, out_channels, kernel_size=(9, 1), padding=(4, 0))
        self.wattn = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 9), padding=(0, 4))
        self.trans = nn.Conv2d(out_channels*2, out_channels, kernel_size=(1, 1))
        self.BN = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
    def forward(self, x):
        # x1 = self.relu(self.BN(self.hattn(x)))
        # x2 = self.relu(self.BN(self.wattn(x)))
        # x = torch.cat([x2, x1], dim=1)
        # x = self.trans(x)
        # x = self.relu(self.BN(x))
        # x = x1 + x2
        # return x
        # x = self.CrossAttention(x)
        # x = self.attn(x)
        return self.double_conv(x)
        # print(x.shape)
        # --------------------------------------------------------------------------
        # x = self.CrossAttention(x)
        # x = x.unsqueeze(dim=1).permute(0,2,1,3,4)
        # x1_1 = self.conv1(x)
        # x1_2 = self.conv2(x)
        # x1_3 = self.conv3(x)
        # x1_4 = x1_1+x1_2+x1_3
        # x1_5 = x1_4.permute(2,0,1,3,4).contiguous().squeeze(0)
        # x1 = self.relu(self.BN(x1_5))
        # x12 = x1.unsqueeze(dim=1).permute(0,2,1,3,4)
        # x2_1 = self.conv4(x12)
        # x2_2 = self.conv5(x12)
        # x2_3 = self.conv6(x12)
        # x2_4 = x2_1+x2_2+x2_3
        # x2_5 = x2_4.permute(2,0,1,3,4).contiguous().squeeze(0) + x1
        # x2 = self.relu(self.BN(x2_5))
        # return x2
        # # ---------------------------------------------------------------------------------
        # x1_1 = self.conv1(x)
        # x1_2 = self.conv3(x)
        # x1_3 = self.conv5(x)
        # x1_4 = x1_1+x1_2+x1_3
        # x1 = self.relu(self.BN(x1_4))
        # x2_1 = self.conv2(x1)
        # x2_2 = self.conv4(x1)
        # x2_3 = self.conv6(x1)
        # x2_4 = x2_1+x2_2+x2_3
        # x2 = self.relu(self.BN(x2_4)) + x1
        # return x2

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)

        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = torch.tensor([x2.size()[2] - x1.size()[2]])
        diffX = torch.tensor([x2.size()[3] - x1.size()[3]])

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # return self.conv(x)
        x = self.conv(x)
        x = self.sigmoid(x)
        return x
