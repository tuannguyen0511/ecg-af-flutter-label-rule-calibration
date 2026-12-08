"""Deterministic PNG calibration plots using only Python stdlib, no new dependencies."""
from __future__ import annotations
import struct,zlib
import numpy as np

# Fixed 5x7 bitmap glyphs used for legible axes and panel labels.
FONT={
'0':['01110','10001','10011','10101','11001','10001','01110'],
'1':['00100','01100','00100','00100','00100','00100','01110'],
'2':['01110','10001','00001','00010','00100','01000','11111'],
'3':['11110','00001','00001','01110','00001','00001','11110'],
'4':['00010','00110','01010','10010','11111','00010','00010'],
'5':['11111','10000','10000','11110','00001','00001','11110'],
'6':['00110','01000','10000','11110','10001','10001','01110'],
'7':['11111','00001','00010','00100','01000','01000','01000'],
'8':['01110','10001','10001','01110','10001','10001','01110'],
'9':['01110','10001','10001','01111','00001','00010','11100'],
'.':['00000','00000','00000','00000','00000','01100','01100'],
' ':['00000']*7,
'A':['01110','10001','10001','11111','10001','10001','10001'],
'B':['11110','10001','10001','11110','10001','10001','11110'],
'C':['01111','10000','10000','10000','10000','10000','01111'],
'D':['11110','10001','10001','10001','10001','10001','11110'],
'E':['11111','10000','10000','11110','10000','10000','11111'],
'I':['01110','00100','00100','00100','00100','00100','01110'],
'L':['10000','10000','10000','10000','10000','10000','11111'],
'M':['10001','11011','10101','10101','10001','10001','10001'],
'N':['10001','11001','10101','10011','10001','10001','10001'],
'O':['01110','10001','10001','10001','10001','10001','01110'],
'P':['11110','10001','10001','11110','10000','10000','10000'],
'R':['11110','10001','10001','11110','10100','10010','10001'],
'S':['01111','10000','10000','01110','00001','00001','11110'],
'T':['11111','00100','00100','00100','00100','00100','00100'],
'V':['10001','10001','10001','10001','10001','01010','00100'],
'X':['10001','10001','01010','00100','01010','10001','10001'],
'Y':['10001','10001','01010','00100','00100','00100','00100']}

W,H=900,700

def calibration_bins(q,y,count=10):
    q=np.asarray(q,dtype=float);y=np.asarray(y,dtype=int)
    if not len(q) or q.shape!=y.shape:raise RuntimeError('T05_PLOT_INPUT_INVALID')
    order=np.argsort(q,kind='stable');parts=np.array_split(order,count)
    return [dict(bin=i+1,n=len(ix),mean_pred=float(np.mean(q[ix])),observed_rate=float(np.mean(y[ix])))
            for i,ix in enumerate(parts)]

def plot_png(bins,panel):
    rgb=bytearray([255]*(W*H*3))
    def pixel(x,y,c):
        if 0<=x<W and 0<=y<H:
            p=(int(y)*W+int(x))*3;rgb[p:p+3]=bytes(c)
    def line(x1,y1,x2,y2,color,w=1):
        steps=max(1,int(max(abs(x2-x1),abs(y2-y1))))
        for k in range(steps+1):
            t=k/steps;x=round(x1+(x2-x1)*t);y=round(y1+(y2-y1)*t)
            for dx in range(-w+1,w):
                for dy in range(-w+1,w):pixel(x+dx,y+dy,color)
    def txt(x,y,s,scale=2):
        for letter in s.upper():
            pattern=FONT.get(letter,FONT[' '])
            for iy,row in enumerate(pattern):
                for ix,b in enumerate(row):
                    if b=='1':
                        for dy in range(scale):
                            for dx in range(scale):pixel(x+ix*scale+dx,y+iy*scale+dy,(25,35,48))
            x+=6*scale
    left,right,top,bottom=125,820,85,580
    # Light grid; y=0 at bottom.
    for k in range(6):
        t=k/5
        yy=round(bottom-(bottom-top)*t);xx=round(left+(right-left)*t)
        line(left,yy,right,yy,(232,237,240))
        line(xx,top,xx,bottom,(232,237,240))
        txt(65,yy-10,f'{t:.1f}',2);txt(xx-16,bottom+19,f'{t:.1f}',2)
    line(left,top,left,bottom,(15,23,35),2)
    line(left,bottom,right,bottom,(15,23,35),2)
    # Ideal calibration line, dashed reference.
    for k in range(50):
        a=k/50;b=min(1,(k+0.5)/50)
        line(left+(right-left)*a,bottom-(bottom-top)*a,left+(right-left)*b,
             bottom-(bottom-top)*b,(135,145,155),1)
    points=[]
    for d in bins:
        x=round(left+(right-left)*d['mean_pred']);y=round(bottom-(bottom-top)*d['observed_rate'])
        points.append((x,y))
    for (x,y),(xx,yy) in zip(points,points[1:]):line(x,y,xx,yy,(11,102,165),3)
    for x,y in points:
        for dx in range(-6,7):
            for dy in range(-6,7):
                if dx*dx+dy*dy<=36:pixel(x+dx,y+dy,(12,105,164))
    txt(350,20,f'M3 {panel} CALIBRATION',3)
    txt(340,635,'MEAN PREDICTED',2)
    txt(12,22,'OBSERVED RATE',2)
    def chunk(t,d):return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
    raw=b''.join(b'\x00'+bytes(rgb[y*W*3:(y+1)*W*3]) for y in range(H))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b'')
