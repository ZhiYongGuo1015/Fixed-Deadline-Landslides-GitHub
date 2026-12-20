import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import train_multitemporal as tm
import compare_pair_selection as pair_module
from bitemporal_train import average_precision, threshold_metrics
from compare_pair_selection import early_view, index_fingerprint
from diagnose_bitemporal import threshold_for_fpr


BUDGETS = (.001, .005, .01, .02, .05)
FACTORS = ("EE", "ME", "EM", "MM")
SEEDS = (42, 137, 2026)


def strategy(base, before, after):
    view = copy.copy(base)
    view.common = np.zeros_like(base.common)
    view.selections = np.full_like(base.selections, -1)
    for i in range(len(base.labels)):
        for j in range(len(tm.WINDOWS)):
            pre = before.selections[i, j, 0, 0]
            post = after.selections[i, j, 1, 0]
            if min(pre, post) >= 0:
                support = base.clear[i, pre] & base.clear[i, post]
                if support.any():
                    view.selections[i, j, :, 0] = (pre, post)
                    view.common[i, j] = support
    view.multiple = view.common
    return view


def effects(stats):
    a,b,c,d = (stats[k] for k in FACTORS)
    return {"pre": ((b-a)+(d-c))/2, "post": ((c-a)+(d-b))/2, "interaction": d-b-c+a, "MM_minus_EE": d-a}


def budget_metrics(values, y, mask, calibration):
    scores = np.where(mask, values, 0)
    result = {}
    for cost in BUDGETS:
        fixed = threshold_metrics(scores, y, calibration[str(cost)])
        matched = threshold_metrics(scores, y, threshold_for_fpr(scores, y, cost))
        result[str(cost)] = {
            "source_transfer": {k: fixed[k] for k in ("recall","fpr","precision")},
            "test_rank_diagnostic": {k: matched[k] for k in ("recall","fpr","precision")},
        }
    return result


def dynamic_bundle(path, windows):
    bundle = tm.Bundle.__new__(tm.Bundle)
    with np.load(path, allow_pickle=False) as f:
        for key in ("images","clear","days","selections","labels","region","block","patch"):
            setattr(bundle,key,f[key])
    bundle.labels = bundle.labels.astype(bool)
    bundle.common = np.zeros((len(bundle.labels),len(windows),*bundle.labels.shape[1:]),bool)
    for i, cutoffs in enumerate(bundle.selections):
        for j, slots in enumerate(cutoffs):
            a,b=slots[:,0]
            if min(a,b)>=0:
                bundle.common[i,j]=bundle.clear[i,a]&bundle.clear[i,b]
    bundle.multiple=bundle.common
    return bundle


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--early",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--windows",nargs="+",type=int,default=(30,60))
    args=p.parse_args()
    tm.WINDOWS=(30,60)
    src=tm.Bundle(args.source/"validation.npz")
    src_inputs={"best":src,"early":early_view(src)}
    cal,models = {},{}
    for seed in SEEDS:
        saved=args.early/f"seed_{seed}"
        lock=json.loads((saved/"frozen.json").read_text())
        reference=args.reference/f"ref_{seed}"
        paths={"early":saved/"early_pair.pt","best":reference/"best_pair.pt"}
        for weight,path in paths.items():
            assert tm.checksum(path)==lock["checkpoint_hash"][weight]
            model=tm.TemporalPooling("best_pair").cuda()
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            source=src_inputs[weight]
            probability=tm.predict(model,source,"best_pair",60)
            fixed=np.where(source.common[:,1],probability,0)
            thresholds={str(rate):threshold_for_fpr(fixed,source.labels,rate) for rate in BUDGETS}
            assert abs(thresholds["0.01"]-lock["thresholds"][weight])<1e-6
            cal[seed,weight],models[seed,weight]=thresholds,model
    tm.WINDOWS=tuple(args.windows)
    pair_module.WINDOWS=tm.WINDOWS
    test=dynamic_bundle(args.data/"independent.npz",tm.WINDOWS)
    assert sorted(set(test.region))==["italy"] and len(test.labels)==500
    earlier=early_view(test)
    views={"EE":earlier,"MM":test,"ME":strategy(test,test,earlier),"EM":strategy(test,earlier,test)}
    blocks=np.unique(test.block)
    report={"fingerprints":index_fingerprint(test),"source_thresholds":{f"{s}.{w}":v for (s,w),v in cal.items()},
            "windows":{},"definitions":"ME substitutes pre, EM substitutes post. Spatial intervals use paired 5-km blocks; weighting is equal across three seeds."}
    arrays={}
    for j,window in enumerate(tm.WINDOWS):
        masks={key:view.common[:,j] for key,view in views.items()}
        common4=np.logical_and.reduce(list(masks.values()))
        common2=masks["EE"]&masks["MM"]
        y=test.labels
        coverage={"all_four_pixels":int(common4.sum()),"all_four_positive":int((common4&y).sum()),
                  "both_native_pixels":int(common2.sum()),"both_native_positive":int((common2&y).sum()),
                  "positive_total":int(y.sum()),"blocks":len(blocks)}
        out={"support":coverage,"runs":{},"aggregate":{}}
        report["windows"][str(window)]=out
        if not (common4&y).any():
            print("FACTORIAL_UNSUPPORTED",window,coverage,flush=True)
            continue
        rng=np.random.default_rng(3420+window)
        draws=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),999)
        for weight in ("best","early"):
            boot_effects={}
            point_effects={}
            for seed in SEEDS:
                model=models[seed,weight]
                scores={k:tm.predict(model,views[k],"best_pair",window) for k in FACTORS}
                aps={key:average_precision(value[common4],y[common4]) for key,value in scores.items()}
                point_effects[seed]=effects(aps)
                bootstrap={}
                for key,value in scores.items():
                    hist=tm.histogram_by_block(value,y,common4,test.block,blocks,bins=512)
                    bootstrap[key]=tm.bins_ap((draws@hist.reshape(len(blocks),-1)).reshape(999,2,512))
                boot_effects[seed]=effects(bootstrap)
                out["runs"][f"{seed}.{weight}"]={"common_four_ap":aps,"marginals":point_effects[seed],
                    "native_two_ap":{key:average_precision(scores[key][common2],y[common2]) for key in ("EE","MM")},
                    "budgets":{key:budget_metrics(value,y,masks[key],cal[seed,weight]) for key,value in scores.items()}}
            summary={}
            for key in point_effects[42]:
                pooled=np.mean([boot_effects[s][key] for s in SEEDS],axis=0)
                arrays[f"{window}.{weight}.{key}"]=pooled
                summary[key]={"mean":float(np.mean([v[key] for v in point_effects.values()])),
                              "interval":np.quantile(pooled,[.025,.975]).tolist()}
            out["aggregate"][weight]=summary
        print("FACTORIAL",window,json.dumps({"support":coverage,"effects":out["aggregate"]}),flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"factorial.json").open("x",encoding="utf-8") as handle: json.dump(report,handle,indent=2,allow_nan=False)
    with (args.output/"factorial_spatial.npz").open("xb") as handle: np.savez_compressed(handle,**arrays)


if __name__=="__main__":
    main()
