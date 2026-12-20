"""Date/footprint-only audit for candidate external archive subsets."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import rasterio.warp
from netCDF4 import Dataset,num2date


def main():
    p=argparse.ArgumentParser()
    p.add_argument("roots",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    all_rows=[]
    for folder in a.roots:
        rows=[]
        for f in sorted(folder.rglob("*.nc")):
            with Dataset(f) as d:
                v=d["time"]
                dates=num2date(v[:],v.units,getattr(v,"calendar","standard"))
                record={
                    "archive":folder.name,"patch":f.name,"region":f.stem.rsplit("_s2_",1)[0],
                    "file_event_date":str(getattr(d,"event_date","")),"date_confidence":str(getattr(d,"date_confidence","")),
                    "first":str(min(dates))[:10],"last":str(max(dates))[:10],
                    "crs": str(getattr(d,"crs",getattr(d["spatial_ref"],"spatial_ref",""))),
                    "x":float(d["x"][64]),"y":float(d["y"][64]),
                }
                m=d["MASK"]
                sample=[slice(None)]*len(m.dimensions)
                sample[m.dimensions.index("time")]=0
                record["positive"]=int(np.any(m[tuple(sample)]==1))
                try:
                    a1,b1=rasterio.warp.transform(record["crs"],"EPSG:4326",[record["x"]],[record["y"]])
                    record["lon"],record["lat"]=a1[0],b1[0]
                except (ValueError,rasterio.errors.CRSError):
                    record["lon"],record["lat"]=None,None
            rows.append(record)
        print(folder,len(rows),Counter((z["region"],z["positive"]) for z in rows),flush=True)
        for name in sorted({z["region"] for z in rows}):
            subset=[z for z in rows if z["region"]==name]
            print(name,"file dates",Counter(z["file_event_date"] for z in subset).most_common(15),flush=True)
            print(name,"sample coordinates",[(z["lat"],z["lon"],z["file_event_date"]) for z in subset if z["positive"]][:4],flush=True)
        all_rows.extend(rows)
    with a.output.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,list(all_rows[0]))
        writer.writeheader();writer.writerows(all_rows)


if __name__=="__main__":
    main()
