import time, torch, torch.nn as nn
torch.manual_seed(0)
def net(): return nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.GELU(),nn.MaxPool2d(2),nn.Conv2d(32,32,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
  nn.Conv2d(32,64,3,padding=1),nn.GELU(),nn.MaxPool2d(2),nn.Conv2d(64,64,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,16))
for N in [64,128]:
    m=net(); opt=torch.optim.Adam(m.parameters()); x=torch.randn(128,1,N,N); y=torch.randn(128,16)
    for i in range(2): l=((m(x)-y)**2).mean(); opt.zero_grad(); l.backward(); opt.step()
    t=time.time(); it=10
    for i in range(it): l=((m(x)-y)**2).mean(); opt.zero_grad(); l.backward(); opt.step()
    dt=(time.time()-t)/it
    print(N,"params",sum(p.numel() for p in m.parameters()),"s/step(batch128)",round(dt,3),"samples/s",round(128/dt))
