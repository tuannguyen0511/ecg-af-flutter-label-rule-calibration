"""Dependency-free (except PyTorch) port of the pinned benchmark xresnet1d101.

Source: helme/ecg_ptbxl_benchmarking, commit
cdbf4e66d7e57d9b6a2657b6024716212b8d0afa
code/models/xresnet1d.py, code/models/basic_conv1d.py

Only default options used by xresnet1d101(input_channels=12, num_classes=2)
are implemented. No fastai import. ConvLayer/ResBlock topology, residual avg
pooling, batch-normalization placement, 3-layer stem, and concat-pooling head
follow the pinned source. Unsupported options fail rather than silently change
architecture. Parameter count is compared with independent formula below.
"""
from __future__ import annotations

import torch
from torch import nn

SOURCE_COMMIT='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa'
SOURCE_MODEL_PATH='code/models/xresnet1d.py'
SOURCE_HEAD_PATH='code/models/basic_conv1d.py'
LAYERS=(3,4,23,3)


def conv_layer(ni:int,nf:int,ks:int,stride:int=1,activation:bool=True,zero_bn:bool=False)->nn.Sequential:
    # Original ConvLayer(..., ndim=1) with BatchNorm and bn_1st=True.
    conv=nn.Conv1d(ni,nf,kernel_size=ks,stride=stride,padding=(ks-1)//2,bias=False)
    nn.init.kaiming_normal_(conv.weight)
    bn=nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight,0. if zero_bn else 1.)
    nn.init.constant_(bn.bias,1e-3)
    modules=[conv,bn]
    if activation:modules.append(nn.ReLU())
    return nn.Sequential(*modules)


class ResidualBottleneck(nn.Module):
    def __init__(self,ci:int,co:int=256,stride:int=1):
        super().__init__()
        if co!=256:raise ValueError('Only pinned 256-channel bottlenecks supported')
        self.convs=nn.Sequential(
            conv_layer(ci,64,1),
            conv_layer(64,64,5,stride=stride),
            conv_layer(64,co,1,activation=False,zero_bn=True)
        )
        branch=[]
        if ci!=co:branch.append(conv_layer(ci,co,1,activation=False))
        # Upstream idpath: pool_first=True inserts AvgPool AFTER ConvLayer.
        if stride!=1:branch.append(nn.AvgPool1d(2,ceil_mode=True))
        self.idpath=nn.Sequential(*branch)
        self.act=nn.ReLU(inplace=True)

    def forward(self,x):
        return self.act(self.convs(x)+self.idpath(x))


class AdaptiveConcatPool1d(nn.Module):
    def forward(self,x):
        return torch.cat([nn.functional.adaptive_max_pool1d(x,1),nn.functional.adaptive_avg_pool1d(x,1)],1)


class XResNet1d101(nn.Sequential):
    def __init__(self,input_channels:int=12,num_classes:int=2):
        # Mirrors XResNet1d(ResBlock, expansion=4, layers=[3,4,23,3])
        # default stem_szs=(32,32,64), widen=1, kernel_size=5.
        stem=[conv_layer(input_channels,32,5,stride=2),conv_layer(32,32,5),conv_layer(32,64,5)]
        stages=[]
        current=64
        for stage_idx,count in enumerate(LAYERS):
            blocks=[]
            for k in range(count):
                stride=2 if stage_idx>0 and k==0 else 1
                blocks.append(ResidualBottleneck(current,stride=stride))
                current=256
            stages.append(nn.Sequential(*blocks))
        # FastAI v1 create_head1d defaults (ps_head=0.5, bn_head=True):
        # concat MaxPool/AvgPool -> Flatten -> BatchNorm(512) -> Dropout(.5)
        # -> Linear(512,2). The Dropout has no parameters.
        head=nn.Sequential(AdaptiveConcatPool1d(),nn.Flatten(),
                           nn.BatchNorm1d(512),nn.Dropout(p=0.5),nn.Linear(512,num_classes))
        super().__init__(*stem,nn.MaxPool1d(3,stride=2,padding=1),*stages,head)
        self.apply(self._init_cnn)

    @staticmethod
    def _init_cnn(m):
        # Upstream init_cnn overwrites convolution/linear weight with Kaiming.
        if getattr(m,'bias',None) is not None:nn.init.constant_(m.bias,0.)
        if isinstance(m,(nn.Conv1d,nn.Linear)):nn.init.kaiming_normal_(m.weight)

    def get_output_layer(self):return self[-1][-1]
    def set_output_layer(self,m):self[-1][-1]=m


def xresnet1d101(*,input_channels:int=12,num_classes:int=2,**kwargs)->XResNet1d101:
    if kwargs:raise ValueError('Unsupported benchmark parameters in pure-torch port: '+','.join(sorted(kwargs)))
    return XResNet1d101(input_channels=input_channels,num_classes=num_classes)


def independent_upstream_param_count(input_channels:int=12,num_classes:int=2)->int:
    """Independent analytical count from upstream layer graph, not port modules.

    A ConvLayer default has k*ci*co conv weights and 2*co BN parameters.
    Stem: 12->32->32->64. Bottlenecks: 33 blocks, 3 convolutions each;
    first block includes a 64->256 projection; other 32 blocks need none.
    Head has BN(512) plus Dense(512,2). No conv biases with BN.
    """
    conv_bn=lambda ci,co,k: ci*co*k+2*co
    total=conv_bn(input_channels,32,5)+conv_bn(32,32,5)+conv_bn(32,64,5)
    for stage_idx,count in enumerate(LAYERS):
        for block_idx in range(count):
            ci=64 if stage_idx==0 and block_idx==0 else 256
            total+=conv_bn(ci,64,1)+conv_bn(64,64,5)+conv_bn(64,256,1)
            if ci!=256:total+=conv_bn(ci,256,1)
    total+=2*512+512*num_classes+num_classes
    return total
