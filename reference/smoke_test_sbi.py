import time, numpy as np, torch, sbi, zuko, scipy, sklearn, matplotlib, pqm
from importlib.metadata import version
for p in ["numpy","scipy","torch","sbi","zuko","pqm","scikit-learn","matplotlib","nflows"]: print(p, version(p))
from sbi.inference import NPE
from sbi.utils import BoxUniform
torch.manual_seed(0)
prior=BoxUniform(torch.tensor([-3.,-3.]),torch.tensor([3.,3.]))
th=prior.sample((5000,)); x=th+0.3*torch.randn_like(th)
t=time.time(); inf=NPE(prior=prior); de=inf.append_simulations(th,x).train(max_num_epochs=30, show_train_summary=False); post=inf.build_posterior(de)
s=post.sample((2000,),x=torch.tensor([0.5,-0.5]),show_progress_bars=False)
print("train+sample s",round(time.time()-t,1),"post mean",s.mean(0).numpy().round(2),"sd",s.std(0).numpy().round(3),"(analytic ~0.5,-0.5 sd~0.3)")
from pqm import pqm_pvalue
print("pqm p same-dist", pqm_pvalue(np.random.randn(500,2), np.random.randn(500,2), num_refs=100, re_tessellation=5))
