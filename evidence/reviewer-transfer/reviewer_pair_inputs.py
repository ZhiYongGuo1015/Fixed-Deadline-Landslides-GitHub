"""Build label-blind selection inputs for a registry of fixed event intervals."""
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from netCDF4 import Dataset, num2date

from bitemporal_prepare import BANDS, SIDE, check_grid, read_cube


RULES=("earliest","maximum","minimum_cloud_shadow","maximum_valid","composite")
SPECTRAL=tuple(BANDS.index(b) for b in ("B04","B08","B11","B12"))


def pre_stability(images,valid,pre):
    scores={index: .5 for index in pre}
    for i in pre:
        other=[j for j in pre if j!=i]
        if len(other)<2:
            continue
        ref_valid=valid[other].sum(axis=0)>=2
        support=ref_valid & valid[i]
        if support.sum()<64:
            continue
        vals=images[other][:,SPECTRAL,:][:,:,support].astype(np.float32)/10000
        vals=np.where(valid[other][:,None,:,:][:,:,support],vals,np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            median=np.nanmedian(vals,axis=0)
        raw=images[i,list(SPECTRAL)][:,support].astype(np.float32)/10000
        scores[i]=1-min(float(np.median(np.abs(raw-median)))/.10,1)
    return scores


def pair_options(pre,post,valid,days,cloud,spectral,chosen_rules):
    invalid=(-1,-1)
    if not pre or not post:
        return {rule:invalid for rule in chosen_rules}
    candidates=[(a,b) for b in post for a in reversed(pre)]
    shared={key:int(np.count_nonzero(valid[key[0]] & valid[key[1]])) for key in candidates}
    maxpair=max(candidates,key=shared.__getitem__)
    valid_fraction=valid.mean(axis=(1,2))
    earlier=(pre[-1],post[0])
    result={"earliest":earlier,"maximum":maxpair}
    if "minimum_cloud_shadow" in chosen_rules:
        result["minimum_cloud_shadow"]=(
            min(reversed(pre),key=lambda i:(cloud[i],-valid_fraction[i])),
            min(post,key=lambda i:(cloud[i],-valid_fraction[i])),
        )
    if "maximum_valid" in chosen_rules:
        result["maximum_valid"]=(max(reversed(pre),key=valid_fraction.__getitem__),max(post,key=valid_fraction.__getitem__))
    if "composite" in chosen_rules:
        def score(pair):
            a,b=pair
            near=(np.exp(days[a]/60)+np.exp(-days[b]/30))/2
            return (shared[pair]/(SIDE*SIDE)+near+spectral[a])/3
        result["composite"]=max((key for key in candidates if shared[key]),key=score) if shared[maxpair] else invalid
    return {k:v if v in shared and shared[v]>0 else invalid for k,v in result.items()}


def read_tile(path, onset, end, windows, rules):
    with Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        check_grid(ds)
        clock=ds["time"]
        stamps=num2date(clock[:],clock.units,getattr(clock,"calendar","standard"))
        ordinals=np.array([date(k.year,k.month,k.day).toordinal() for k in stamps])
        order=np.argsort(ordinals,kind="stable")
        ordinals=ordinals[order]
        day=np.where(ordinals<onset,ordinals-onset,ordinals-end)
        scl=read_cube(ds["SCL"])[order]
        valid=np.isin(scl,(4,5,6))
        cloud=np.isin(scl,(3,8,9,10)).mean(axis=(1,2))
        images=np.empty((len(day),10,SIDE,SIDE),np.uint16)
        for k,name in enumerate(BANDS):
            band=read_cube(ds[name])[order]
            valid &= np.isfinite(band)&(band>=0)&(band<=10000)
            images[:,k]=np.clip(np.nan_to_num(band,nan=0),0,10000)
        labels=read_cube(ds["MASK"])
        label=labels[0].astype(np.uint8)
        if not np.all(labels==label) or not np.isin(label,(0,1)).all(): raise ValueError(path.name)
        crs=str(getattr(ds,"crs",getattr(ds["spatial_ref"],"spatial_ref","unknown")))
        block=f"{hashlib.sha1(crs.encode()).hexdigest()[:8]}:{int(ds['x'][64]//5000)}:{int(ds['y'][64]//5000)}"
        source_date=str(getattr(ds,"event_date",""))
    qualified=valid.mean(axis=(1,2))>=.5
    pre=np.flatnonzero(qualified&(ordinals<onset)).tolist()
    stab=pre_stability(images,valid,pre) if "composite" in rules else {}
    slots={k:np.full((len(windows),2,2),-1,dtype=np.int16) for k in rules}
    for i,window in enumerate(windows):
        post=np.flatnonzero(qualified&(ordinals>end)&(ordinals<=end+window)).tolist()
        result=pair_options(pre,post,valid,day,cloud,stab,rules)
        for key in rules:
            slots[key][i,:,0]=result[key]
        if result["maximum"][0]>=0:
            a,b=result["maximum"]
            # Preserve both nearest-by-time inputs even when their joint support is empty.
            slots["maximum"][i,0,1]=next((v for v in reversed(pre) if v!=a),-1)
            slots["maximum"][i,1,1]=next((v for v in post if v!=b),-1)
    indices=np.unique(np.concatenate([m[m>=0] for m in slots.values()]))
    for selection in slots.values():
        real=selection>=0
        selection[real]=np.searchsorted(indices,selection[real])
    return images[indices],valid[indices],day[indices],slots,label,block,source_date


def prepare(phase, members, windows, rules, output):
    n=len(members)
    x=np.zeros((n,15,10,SIDE,SIDE),np.uint16)
    q=np.zeros((n,15,SIDE,SIDE),bool)
    days=np.zeros((n,15),np.int16)
    selections={name:np.full((n,len(windows),2,2),-1,np.int16) for name in rules}
    labels=np.zeros((n,SIDE,SIDE),np.uint8)
    events,patches,blocks,dates=[],[],[],[]
    for i,(path,event,start,end) in enumerate(members):
        values,valid,offset,slots,labels[i],block,src=read_tile(path,start,end,windows,rules)
        ns=len(offset)
        x[i,:ns],q[i,:ns],days[i,:ns]=values,valid,offset
        for name in rules:
            selections[name][i]=slots[name]
        events.append(event); patches.append(path.name); blocks.append(block); dates.append(src)
        if (i+1)%100==0 or i+1==n:
            print("PACK",phase,i+1,n,flush=True)
    with (output/f"{phase}.npz").open("xb") as handle:
        np.savez_compressed(handle,images=x,clear=q,days=days,labels=labels,
                            selections=selections["maximum"],patch=np.array(patches),region=np.array(events),
                            block=np.array(blocks),file_date=np.array(dates),
                            **{f"rule_{k}":v for k,v in selections.items()})
    return {event:{"patches":events.count(event),"positives":int(labels[np.array(events)==event].any(axis=(1,2)).sum()),
                   "date_histogram":dict(Counter(v for k,v in zip(events,dates) if k==event)),
                   "blocks":len({b for k,b in zip(events,blocks) if k==event})} for event in sorted(set(events))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--windows",type=int,nargs="+",required=True)
    p.add_argument("--primary-only",action="store_true")
    a=p.parse_args()
    registry=json.loads(a.registry.read_text(encoding="utf-8-sig"))
    rules=("earliest","maximum") if a.primary_only else RULES
    a.output.mkdir(parents=True,exist_ok=False)
    report={"registry":registry,"registry_sha256":hashlib.sha256(a.registry.read_bytes()).hexdigest(),"cutoffs":a.windows,"rules":rules,"splits":{}}
    for phase,entries in registry["splits"].items():
        members=[]
        for spec in entries:
            start,end=(date.fromisoformat(x).toordinal() for x in spec["interval"])
            for folder in spec["archives"]:
                for f in sorted((Path("data/netcdf")/folder).glob("*.nc")):
                    if f.stem.rsplit("_s2_",1)[0] != spec["prefix"]:
                        continue
                    if "only_ids" in spec and f.name not in spec["only_ids"]:
                        continue
                    members.append((f,spec["event"],start,end))
        if not members or len({row[0].name for row in members})!=len(members):
            raise ValueError(f"Missing/duplicate cohort in {phase}")
        report["splits"][phase]=prepare(phase,members,a.windows,rules,a.output)
    with (a.output/"design.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print("DESIGN",json.dumps(report["splits"]),flush=True)


if __name__=="__main__":
    main()
