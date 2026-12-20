"""FC-Siam-diff style matched training and prospectively fixed selection evaluation."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_multitemporal as tm
from bitemporal_train import average_precision, convolution_block, threshold_metrics
from compare_pair_selection import index_fingerprint
from diagnose_bitemporal import threshold_for_fpr
from reviewer_factorial import BUDGETS, budget_metrics, dynamic_bundle

SEEDS=(42,137,2026)
POLICIES=("earliest","maximum","minimum_cloud_shadow","maximum_valid","composite")
TRAINED=("earliest","maximum","composite")


class SiamDiff(nn.Module):
    def __init__(self, _arm):
        super().__init__()
        widths=(16,32,64)
        self.encoder=nn.ModuleList(convolution_block(a,b) for a,b in zip((11,*widths),widths))
        self.center=convolution_block(64,128)
        self.expand=nn.ModuleList(nn.ConvTranspose2d(a,b,2,stride=2) for a,b in zip((128,64,32),reversed(widths)))
        self.decoder=nn.ModuleList(convolution_block(2*w,w) for w in reversed(widths))
        self.head=nn.Conv2d(16,1,1)

    def forward(self, images, quality, present, _days):
        def features(index):
            q=(quality[:,index]&present[:,index,None,None]).unsqueeze(1)
            return torch.cat((images[:,index]*q,q.to(images.dtype)),dim=1)
        x=torch.cat((features(0),features(2)),dim=0)
        skip=[]
        for layer in self.encoder:
            x=layer(x)
            a,b=x.chunk(2)
            skip.append(torch.abs(a-b))
            x=F.max_pool2d(x,2)
        a,b=self.center(x).chunk(2)
        x=torch.abs(a-b)
        for expand,block,shortcut in zip(self.expand,self.decoder,reversed(skip)):
            x=block(torch.cat((expand(x),shortcut),dim=1))
        return self.head(x).squeeze(1)


def views(path, windows):
    base=dynamic_bundle(path,windows)
    result={}
    with np.load(path,allow_pickle=False) as container:
        for name in POLICIES:
            view=copy.copy(base)
            view.selections=container[f"rule_{name}"]
            view.common=np.zeros_like(base.common)
            for i,cutoffs in enumerate(view.selections):
                for j,slots in enumerate(cutoffs):
                    a,b=slots[:,0]
                    if min(a,b)>=0:
                        view.common[i,j]=base.clear[i,a]&base.clear[i,b]
            view.multiple=view.common
            result[name]=view
    if not np.array_equal(base.common,result["maximum"].common):
        raise ValueError("Maximum support inconsistent")
    return result


def lock_thresholds(model, validation):
    scores=tm.predict(model,validation,"best_pair",60)
    masked=np.where(validation.common[:,1],scores,0)
    return {str(r):threshold_for_fpr(masked,validation.labels,r) for r in BUDGETS}


def training(a):
    train,validation=(views(a.source/f"{key}.npz",(30,60)) for key in ("train","validation"))
    assert set(train["maximum"].region)=={"chimanimani","dominicamaria"}
    assert set(validation["maximum"].region)=={"hiroshima"}
    tm.TemporalPooling=SiamDiff
    a.output.mkdir(parents=True,exist_ok=False)
    freeze={"seed":a.seed,"epochs":12,"batch":16,"architectural_reference":"Daudt et al. 2018 FC-Siam-diff style, three shared scales and absolute-difference skips",
            "source_hash":tm.checksum(a.source/"design.json"),"arms":{}}
    for rule in TRAINED:
        model,weights,_,history,selected=tm.fit("best_pair",train[rule],validation[rule],a.seed,12,16)
        output=a.output/f"{rule}.pt"
        torch.save(weights,output)
        freeze["arms"][rule]={"weights_sha256":tm.checksum(output),"thresholds":lock_thresholds(model,validation[rule]),
                            "selected_epoch":selected,"history":history,"parameters":sum(t.numel() for t in model.parameters()),
                            "training_support":int(train[rule].common[:,1].sum()),
                            "training_positive_support":int((train[rule].common[:,1]&train[rule].labels).sum())}
        print("SIAM_LOCK",a.seed,rule,selected,flush=True)
    with (a.output/"freeze.json").open("x",encoding="utf-8") as file:json.dump(freeze,file,indent=2)


def paired_intervals(reference, comparator, y, shared, groups, draws, blocks):
    results=[]
    for values in (reference,comparator):
        hist=tm.histogram_by_block(values,y,shared,groups,blocks,bins=512)
        results.append(tm.bins_ap((draws @ hist.reshape(len(blocks),-1)).reshape(len(draws),2,512)))
    return np.quantile(results[1]-results[0],[.025,.975]).tolist()


def event_results(view_set, scores, threshold, policy,window,event,reference,ref_policy):
    first=view_set["maximum"]
    selected=first.region==event
    y=first.labels[selected]
    idx=tm.WINDOWS.index(window)
    support=view_set[policy].common[selected,idx]
    joint=support&view_set[ref_policy].common[selected,idx]
    blocks=np.unique(first.block[selected])
    positive=int(y.sum())
    values=scores[selected]
    masked=np.where(support,values,0)
    ref_view=reference[selected]
    shared=average_precision(values[joint],y[joint])
    ref_shared=average_precision(ref_view[joint],y[joint])
    ci=None
    if shared is not None and ref_shared is not None and len(blocks)>=4:
        draws=np.random.default_rng(955+window).multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),999)
        ci=paired_intervals(ref_view,values,y,joint,first.block[selected],draws,blocks)
    return {
        "patches":int(selected.sum()),"background_patches":int((~y.any(axis=(1,2))).sum()),"blocks":len(blocks),
        "inventory_coverage":int((support&y).sum())/max(1,positive),
        "full_ap":average_precision(masked,y),"intersection_ap":shared,"reference_ap_on_intersection":ref_shared,
        "intersection_positive_pixels":int((joint&y).sum()),"spatial_interval_difference":ci,
        "budgets":budget_metrics(values,y,support,threshold),
    }


def evaluation(a):
    with np.load(a.test/"independent.npz",allow_pickle=False) as handle:
        assert handle["selections"].shape[1]==2
    test=views(a.test/"independent.npz",(30,60))
    base=test["maximum"]
    events=sorted(set(base.region))
    if len(events)<2 or set(events)&{"chimanimani","dominicamaria","hiroshima","hokkaido","italy","itogon","thrissur"}:
        raise ValueError("New independent test cohort overlaps a previously opened region")
    for event in events:
        y=base.labels[base.region==event]
        if not (y.any(axis=(1,2)).any() and (~y.any(axis=(1,2))).any()):
            raise ValueError(f"{event} requires both inventory and unlabelled patches")
    with (a.models/f"seed_{a.seed}"/"freeze.json").open() as handle: freeze=json.load(handle)
    if freeze["source_hash"]!=tm.checksum(a.source/"design.json"):raise ValueError("Source content changed")
    validation=views(a.source/"validation.npz",(30,60))
    report={"seed":a.seed,"fingerprints":index_fingerprint(base),"registered_test":json.loads((a.test/"design.json").read_text()),
            "thresholds":{},"windows":{}}
    siam={}
    for policy in TRAINED:
        arch=SiamDiff("best_pair").cuda()
        weights=a.models/f"seed_{a.seed}"/f"{policy}.pt"
        if tm.checksum(weights)!=freeze["arms"][policy]["weights_sha256"]:raise ValueError("Siamese checkpoint changed")
        arch.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        siam[policy]=arch
        report["thresholds"][f"siam_{policy}"]=freeze["arms"][policy]["thresholds"]
    old={}
    oldroot=a.old_early/f"seed_{a.seed}"
    lock=json.loads((oldroot/"frozen.json").read_text())
    for policy,path in {"earliest":oldroot/"early_pair.pt","maximum":a.reference/f"ref_{a.seed}"/"best_pair.pt"}.items():
        raw=tm.TemporalPooling("best_pair").cuda()
        if tm.checksum(path)!=lock["checkpoint_hash"]["early" if policy=="earliest" else "best"]:
            raise ValueError("Previously frozen checkpoint changed")
        raw.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        old[policy]=raw
        thresholds=lock_thresholds(raw,validation[policy])
        if abs(thresholds["0.01"]-lock["thresholds"]["early" if policy=="earliest" else "best"])>1e-6:
            raise ValueError(f"Extended source pack changed the old locked threshold for {policy}")
        report["thresholds"][f"old_{policy}"]=thresholds
    for window in tm.WINDOWS:
        table={}
        for family,models in (("siam",siam),("old",old)):
            cache={}
            for weight,model in models.items():
                tested=POLICIES if weight=="maximum" else (weight,)
                for policy in tested:
                    cache[weight,policy]=tm.predict(model,test[policy],"best_pair",window)
            ref=cache["maximum","maximum"]
            for (weight,policy),values in cache.items():
                for event in events:
                    item=event_results(test,values,report["thresholds"][f"{family}_{weight}"],policy,window,event,ref,"maximum")
                    table.setdefault(event,{})[f"{family}.{weight}.{policy}"]=item
        report["windows"][str(window)]=table
        print("NEW_EVENT",a.seed,window,json.dumps({event:{k:m["full_ap"] for k,m in v.items()} for event,v in table.items()}),flush=True)
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"results.json").open("x",encoding="utf-8") as file:json.dump(report,file,indent=2,allow_nan=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("fit","evaluate"),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--models",type=Path)
    p.add_argument("--old-early",type=Path)
    p.add_argument("--reference",type=Path,default=Path("."))
    p.add_argument("--test",type=Path)
    a=p.parse_args()
    (training if a.mode=="fit" else evaluation)(a)


if __name__=="__main__":
    main()
