"""Manifest and 224-pixel image cache for ISIC 2019.

Source of each image: MSK if the name ends in _downsampled, otherwise BCN or HAM from the lesion identifier;
HAM10000 images are split into acquisition sources with --ham-meta. Images without a source are excluded.

  python prepare_isic2019.py --root /path/to/isic2019 --ham-meta /path/to/HAM10000_metadata
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image


def load(job):
    p, size = job
    im = Image.open(p)
    im.draft("RGB", (size * 2, size * 2))
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--images", default="ISIC_2019_Training_Input")
    ap.add_argument("--gt", default="ISIC_2019_Training_GroundTruth.csv")
    ap.add_argument("--meta", default="ISIC_2019_Training_Metadata.csv")
    ap.add_argument("--ham-meta", default="")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-cell", type=int, default=0, help="report only; cells are never dropped here")
    args = ap.parse_args()

    CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]

    gt = pd.read_csv(os.path.join(args.root, args.gt))
    meta = pd.read_csv(os.path.join(args.root, args.meta))
    df = gt.merge(meta, on="image", how="left")
    df = df[df[CLASSES].sum(1) == 1].copy()
    df["label_name"] = df[CLASSES].idxmax(1)
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(CLASSES)})

    lid = df["lesion_id"].fillna("").astype(str)
    src = np.where(df["image"].str.endswith("_downsampled"), "MSK",
                   np.where(lid.str.startswith("BCN"), "BCN", np.where(lid.str.startswith("HAM"), "HAM", "")))
    df["site_name"] = src
    if args.ham_meta:
        hm = pd.read_csv(args.ham_meta, sep=None, engine="python")
        ds = dict(zip(hm["image_id"], hm["dataset"]))
        is_ham = df["site_name"] == "HAM"
        df.loc[is_ham, "site_name"] = ["HAM:" + str(ds.get(i, "unknown")) for i in df.loc[is_ham, "image"]]
    unknown = df["site_name"].isin(["", "HAM:unknown"])
    if unknown.any():
        print(f"{unknown.sum()} images without a determinable source are excluded, e.g. "
              f"{list(df.loc[unknown, 'image'][:5])}")
    df = df[~unknown].copy()
    df["group"] = np.where(lid[df.index].str.len() > 0, lid[df.index], df["image"])
    sites = sorted(df["site_name"].unique())
    df["site"] = df["site_name"].map({s: i for i, s in enumerate(sites)})
    df = df.reset_index(drop=True)

    tab = pd.crosstab(df["label_name"], df["site_name"]).reindex(CLASSES)
    print("\nImages per class and source:\n", tab.to_string())
    print("\nLesions per class and source:\n",
          df.groupby(["label_name", "site_name"])["group"].nunique().unstack(fill_value=0).reindex(CLASSES).to_string())

    out = f"isic{args.size}.npy"
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(df), args.size, args.size, 3))
    with Pool(args.workers) as pool:
        for i, a in enumerate(pool.imap(load, [(os.path.join(args.root, args.images, n + ".jpg"), args.size) for n in df["image"]], chunksize=64)):
            arr[i] = a
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(df)} images")
    arr.flush()
    df[["image", "label", "label_name", "site", "site_name", "group", "age_approx", "sex",
        "anatom_site_general"]].to_csv("isic_manifest.csv", index=False)
    print(f"\nwrote isic_manifest.csv and {out}: {len(df)} images, {len(sites)} sources")


if __name__ == "__main__":
    main()
