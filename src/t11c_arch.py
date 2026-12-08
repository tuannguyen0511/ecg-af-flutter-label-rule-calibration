"""Pure Torch ports of pinned inception1d and resnet1d_wang, default benchmark head."""
import ast, hashlib, zipfile, re
from typing import Optional,Collection,Union
from pathlib import Path
import torch
from torch import nn
from t11c_io import req,sha
COMMIT='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa'
class ConcatPool(nn.Module):
    def __init__(self):
        super().__init__();self.mp=nn.AdaptiveMaxPool1d(1);self.ap=nn.AdaptiveAvgPool1d(1)
    def forward(self,x):return torch.cat((self.mp(x),self.ap(x)),1)
def head(nf,nc=2):return nn.Sequential(ConcatPool(),nn.Flatten(1),nn.BatchNorm1d(2*nf),nn.Dropout(.5),nn.Linear(2*nf,nc))
def conv(ni,nf,k,s=1):return nn.Conv1d(ni,nf,k,stride=s,padding=(k-1)//2,bias=False)
class IncBlock(nn.Module):
    def __init__(self,ni):
        super().__init__();self.bottleneck=conv(ni,32,1);self.convs=nn.ModuleList([conv(32,32,k) for k in (39,19,9)]);self.conv_bottle=nn.Sequential(nn.MaxPool1d(3,1,1),conv(ni,32,1));self.bn_relu=nn.Sequential(nn.BatchNorm1d(128),nn.ReLU())
    def forward(self,x):
        z=self.bottleneck(x);return self.bn_relu(torch.cat([m(z) for m in self.convs]+[self.conv_bottle(x)],1))
class Shortcut(nn.Module):
    def __init__(self,ni):
        super().__init__();self.act_fn=nn.ReLU(True);self.conv=conv(ni,128,1);self.bn=nn.BatchNorm1d(128)
    def forward(self,x,y):return self.act_fn(y+self.bn(self.conv(x)))
class IncBackbone(nn.Module):
    def __init__(self):
        super().__init__();self.im=nn.ModuleList([IncBlock(12 if i==0 else 128) for i in range(6)]);self.sk=nn.ModuleList([Shortcut(12),Shortcut(128)])
    def forward(self,x):
        r=x
        for i,m in enumerate(self.im):
            x=m(x)
            if i%3==2:x=self.sk[i//3](r,x);r=x.clone()
        return x
class Inception(nn.Module):
    def __init__(self):super().__init__();self.layers=nn.Sequential(IncBackbone(),head(128))
    def forward(self,x):return self.layers(x)
class ResBlock(nn.Module):
    def __init__(self,stride):
        super().__init__();self.conv1=conv(128,128,5,stride);self.bn1=nn.BatchNorm1d(128);self.relu=nn.ReLU(True);self.conv2=conv(128,128,3);self.bn2=nn.BatchNorm1d(128);self.downsample=nn.Sequential(conv(128,128,1,stride),nn.BatchNorm1d(128)) if stride!=1 else None
    def forward(self,x):
        y=self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))));r=x if self.downsample is None else self.downsample(x);return self.relu(y+r)
def new_model(name):
    if name=='M4':return Inception()
    req(name=='M5','MODEL_NAME');return nn.Sequential(conv(12,128,7),nn.BatchNorm1d(128),nn.ReLU(True),nn.Sequential(ResBlock(1)),nn.Sequential(ResBlock(2)),nn.Sequential(ResBlock(2)),head(128))
def independent_counts():
    # Conv weights + BN gamma/beta + head BN/linear; no running-stat buffers.
    inc=sum(ni*32+32*32*(39+19+9)+ni*32+2*128 for ni in [12]+[128]*5)+sum(ni*128+2*128 for ni in (12,128))
    res=12*128*7+2*128+3*(128*128*(5+3)+4*128)+2*(128*128+2*128)
    hd=2*256+256*2+2
    return {'M4':inc+hd,'M5':res+hd}
def pinned_sources(root):
    p=root/f'cache/T04/upstream/ecg_ptbxl_benchmarking_{COMMIT}.zip';receipt=root/'cache/T04/upstream/ecg_ptbxl_benchmarking/T04_ARCHIVE_SHA256.txt'
    req(p.is_file() and p.stat().st_size==40747589 and receipt.is_file(),'PINNED_ARCHIVE_OR_RECEIPT');digest=sha(p);req(digest in receipt.read_text(encoding='utf-8-sig').lower(),'ARCHIVE_RECEIPT_SHA_MISMATCH')
    dst=root/'cache/T11C/upstream';req(dst.resolve().is_relative_to(root.resolve()),'CACHE_ESCAPE');dst.mkdir(parents=True,exist_ok=True);sources={}
    with zipfile.ZipFile(p) as z:
        for name in ('inception1d.py','resnet1d.py','basic_conv1d.py'):
            entries=[i for i in z.infolist() if i.filename.endswith('/code/models/'+name) or i.filename=='code/models/'+name];req(len(entries)==1 and entries[0].file_size<200000,'ARCHIVE_MEMBER '+name);b=z.read(entries[0]);q=dst/name;req(not q.is_symlink() and (not q.exists() or q.read_bytes()==b),'SOURCE_CONFLICT '+name)
            if not q.exists():q.write_bytes(b);q.chmod(0o444)
            sources[name]=b.decode('utf-8-sig');print('T11C_PINNED_SOURCE',name,sha(q),flush=True)
    return sources,digest
def reference(sources,name):
    # Compile only required definition nodes from the checksum-verified archive.
    # Replace the fastai-only default head with its documented pure Torch operations.
    def bn_drop_lin(ni,no,bn=True,p=0.,actn=None):
        layers=[nn.BatchNorm1d(ni)] if bn else []
        if p:layers.append(nn.Dropout(p))
        layers.append(nn.Linear(ni,no))
        if actn is not None:layers.append(actn)
        return layers
    b=ast.parse(sources['basic_conv1d.py']);names_head={'AdaptiveConcatPool1d','create_head1d'};nodes_head=[x for x in b.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names_head];req({x.name for x in nodes_head}==names_head,'UPSTREAM_HEAD_SCHEMA')
    head_ns={'torch':torch,'nn':nn,'Optional':Optional,'Collection':Collection,'Floats':Union[float,list],'Flatten':nn.Flatten,'listify':lambda x:list(x) if isinstance(x,(list,tuple)) else [x],'bn_drop_lin':bn_drop_lin}
    exec(compile(ast.Module(body=nodes_head,type_ignores=[]),'<verified upstream head>','exec'),head_ns)
    create_head1d=head_ns['create_head1d']
    names={'conv','noop','InceptionBlock1d','Shortcut1d','InceptionBackbone','Inception1d','inception1d'} if name=='M4' else {'conv','BasicBlock1d','ResNet1d','resnet1d_wang'}
    tree=ast.parse(sources['inception1d.py' if name=='M4' else 'resnet1d.py']);nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names];req({n.name for n in nodes}==names,'UPSTREAM_DEFINITION_MISSING')
    ns={'torch':torch,'nn':nn,'F':torch.nn.functional,'create_head1d':create_head1d};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<verified upstream definitions>','exec'),ns)
    return ns['inception1d' if name=='M4' else 'resnet1d_wang'](input_channels=12,num_classes=2)
def verify_port(sources,name):
    m=new_model(name);r=reference(sources,name);n=independent_counts()[name];req(sum(p.numel() for p in m.parameters())==sum(p.numel() for p in r.parameters())==n,'PARAMETER_COUNT '+name)
    # state order and dimensions must agree; use the same weights for output comparison.
    a=m.state_dict();b=r.state_dict();req(len(a)==len(b) and all(x.shape==y.shape and x.dtype==y.dtype for x,y in zip(a.values(),b.values())),'STATE_LAYOUT '+name);r.load_state_dict(dict(zip(b,a.values())),strict=True)
    m.eval();r.eval();x=torch.linspace(-1,1,12*256).reshape(1,12,256).repeat(2,1,1)
    with torch.no_grad():req(torch.allclose(m(x),r(x),rtol=1e-6,atol=1e-7),'PORT_FORWARD '+name)
    print('T11C_PORT_PASS',name,n,flush=True);return n
