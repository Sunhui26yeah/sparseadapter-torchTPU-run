"""Analysis of trace/followup_precision, as fixed in PLAN.md. Standard library only."""
import json,zipfile,io,ast,os,statistics as st
import pathlib;F=str(pathlib.Path(__file__).resolve().parent)+'/';T=F+'../';SE=[42,1,2,3,4];TC=2.7764451
def d(g,s):
    if s==42 and g!='tpu_default': return T+('gpu_full' if g=='gpu' else 'attempt-6')
    return F+f'runs/{g}_s{s}'
def masks(p):
    z=zipfile.ZipFile(p+'/results/masks.npz');o={}
    for n in z.namelist():
        b=z.read(n);h=int.from_bytes(b[8:10],'little');o[n]=b[10+h:]
    return o
def agree(a,b):
    assert a.keys()==b.keys() and all(len(a[k])==len(b[k]) for k in a)
    return 1-sum((int.from_bytes(a[k],'little')^int.from_bytes(b[k],'little')).bit_count() for k in a)/9437184
R={};M={}
for g in ['gpu','tpu_highest','tpu_default']:
    for s in SE:
        p=d(g,s)
        if not os.path.exists(p+'/results/eval_results.json'): print('missing',g,s);continue
        e=json.load(open(p+'/results/eval_results.json'));t=json.load(open(p+'/results/train_results.json'));m=json.load(open(p+'/meta.json'))
        R[g,s]=dict(acc=e['eval_accuracy']*100,f1=e['eval_f1']*100,dev_loss=e['eval_loss'],train_loss=t['train_loss'],train_s=t['train_runtime']);M[g,s]=masks(p)
        print(g,s,{k:round(v,4) for k,v in R[g,s].items()},'wall',m.get('wall_time_s'))
for g in ['gpu','tpu_highest','tpu_default']:
    x=[R[g,s] for s in SE if (g,s) in R]
    print(g,'n',len(x),{k:(round(st.mean(v[k] for v in x),4),round(st.stdev(v[k] for v in x),4) if len(x)>1 else None) for k in x[0]})
for a,b in [('tpu_default','tpu_highest'),('tpu_default','gpu'),('tpu_highest','gpu')]:
    S=[s for s in SE if (a,s) in R and (b,s) in R];print('\n',a,'-',b,'seeds',S)
    if len(S)<5: print('  incomplete'); 
    print('  mask agreement',[round(agree(M[a,s],M[b,s]),4) for s in S])
    for k in ['acc','f1','dev_loss','train_loss']:
        D=[R[a,s][k]-R[b,s][k] for s in S]
        if len(D)==5:
            m=st.mean(D);h=TC*st.stdev(D)/5**.5;print(f'  {k}: diffs {[round(x,4) for x in D]} mean {m:.4f} 95% CI [{m-h:.4f}, {m+h:.4f}]')
