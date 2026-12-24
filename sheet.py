import sys,os,re,struct,zlib
def half(h):
    s=(h>>15)&1;e=(h>>10)&31;m=h&1023
    v=(m/1024.0)*2**-14 if e==0 else (float('inf') if e==31 else (1+m/1024.0)*2**(e-15))
    return -v if s else v
def load(path):
    m=re.search(r'-(\d+)x(\d+)-f(\d+)-b(\d+)\.raw',path); w,h,f,b=map(int,m.groups())
    d=open(path,'rb').read(); px=[]
    for i in range(w*h):
        p=d[i*b:(i+1)*b]
        if f in(80,81): r,g,bb,a=p[2],p[1],p[0],p[3]
        elif f in(70,71): r,g,bb,a=p[0],p[1],p[2],p[3]
        elif f==115:
            v=[half(x) for x in struct.unpack('<4H',p)]; r,g,bb,a=[max(0,min(255,int((x if (x==x and abs(x)!=float("inf")) else (255 if x==float("inf") else 0)) * (255 if abs(x)!=float("inf") and x==x else 1)))) for x in v]
        elif f==10 or f==1: r=g=bb=p[0];a=255
        elif f==65:
            v=[half(x) for x in struct.unpack('<2H',p)]; r=max(0,min(255,int(v[0]*127+128)));g=max(0,min(255,int(v[1]*127+128)));bb=0;a=255
        else: r=g=bb=128;a=255
        # composite over checker
        x,y=i%w,i//w; bg=170 if ((x//6+y//6)&1) else 110
        px.append(tuple((c*a+bg*(255-a))//255 for c in (r,g,bb)))
    return w,h,px
def png(path,W,H,rows):
    raw=b''.join(b'\x00'+bytes(r) for r in rows)
    ch=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
    open(path,'wb').write(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+ch(b'IDAT',zlib.compress(raw,6))+ch(b'IEND',b''))
out=sys.argv[1]; files=sys.argv[2:]
cell=110; cols=10
imgs=[load(f) for f in files]
n=len(imgs); R=(n+cols-1)//cols
W,H=cols*cell,R*cell
canvas=[[40]*(W*3) for _ in range(H)]
for k,(w,h,px) in enumerate(imgs):
    ox,oy=(k%cols)*cell,(k//cols)*cell
    sc=max(w,h)/ (cell-4)
    for y in range(cell-4):
        for x in range(cell-4):
            sx,sy=int(x*sc),int(y*sc)
            if sx<w and sy<h:
                r,g,b=px[sy*w+sx]; row=canvas[oy+y]; i=(ox+x)*3; row[i:i+3]=[r,g,b]
png(out,W,H,canvas)
print(out,n)
