import pathlib,sys,os,runpy,torch
W=pathlib.Path(__file__).resolve().parent;SRC=W.parent/'author_repro_20261201/src';sys.path.insert(0,str(SRC));os.chdir(SRC)
import trainers.bimors as b
mode=os.environ.get('BIMORS_DIAG','')
if mode=='freeze_pt':
 orig=b.BiMoRS.build_model
 def build(self):
  orig(self)
  for p in self.model.token_gen.parameters():p.requires_grad_(False)
  print('DIAGNOSTIC: text projection frozen; all other settings unchanged',flush=True)
 b.BiMoRS.build_model=build
elif mode=='visual_only':
 orig=b.CrossAttention.forward
 def forward(self,data,prompt,mask=None):return orig(self,data[:,:1,:],prompt,mask)
 b.CrossAttention.forward=forward
runpy.run_path(str(SRC/'train.py'),run_name='__main__')
