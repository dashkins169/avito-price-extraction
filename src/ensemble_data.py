"""Load and align the model probability tables."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from common import NONE

def assemble(split,df,score_dirs,root):
    z=[]
    for k in (4,6):
        x=pd.read_csv(score_dirs[k]/f'v{k}_{split}_candidate_scores.csv',dtype={'chat_id':str,'price':str},keep_default_na=False)
        x['row']=x.chat_id.map(pd.Series(np.arange(len(df)),index=df.chat_id)).astype(int)
        g=x.groupby(['row','price'],sort=False).logit
        a=g.agg(logsumexp).rename('logit').reset_index();v=a.logit/1.5
        den=v.groupby(a.row).transform(lambda t:np.logaddexp(0.,logsumexp(t.to_numpy())))
        a[f'p{k}']=np.exp(v-den);a[f'n{k}']=np.exp(-den);z.append(a[['row','price',f'p{k}',f'n{k}']])
    z=z[0].merge(z[1],on=['row','price'],how='outer',validate='one_to_one',sort=False)
    for k,folder in [(2,'v12_epoch2'),(1,'v12_recovery')]:
        x=pd.read_csv(root/folder/f'v12_{split}_restricted_scores.csv',dtype={'chat_id':str,'price':str},keep_default_na=False)
        x['row']=x.chat_id.map(pd.Series(np.arange(len(df)),index=df.chat_id)).astype(int)
        x=x[['row','price','prob','none_prob']].rename(columns={'prob':f'q{k}','none_prob':f'm{k}'})
        z=z.merge(x,on=['row','price'],how='outer' if k==2 else 'left',validate='one_to_one',sort=False)
    assert not z.isna().any().any()
    z['b']=(z.p4+z.p6)/2;z['nb']=(z.n4+z.n6)/2
    z['e2']=.25*z.b+.75*z.q2;z['ne2']=.25*z.nb+.75*z.m2
    z['mix']=.25*z.b+.25*z.q1+.50*z.q2;z['nmix']=.25*z.nb+.25*z.m1+.50*z.m2
    z['v']=df.vertical.to_numpy()[z.row]
    return z

def top(z,probs,n):
    t=z[['row','price']].assign(p=probs).sort_values('p',ascending=False,kind='stable').drop_duplicates('row').set_index('row').reindex(np.arange(n))
    return t.price.fillna(NONE).to_numpy(),t.p.fillna(0.).to_numpy(float)


