# ISIC 2019: multi-class design check and end-to-end training

Design check from counts (no images needed):

```bash
cd src
python designcheck.py ../examples/isic2019_lesions.csv
python designcheck.py ../examples/isic2019_images.csv
```

End-to-end experiments (Table 5 and Supplementary Table S8):

1. Download the ISIC 2019 training data (images, ground truth, metadata) from https://challenge.isic-archive.com/data/#2019
   and the HAM10000 metadata (Harvard Dataverse, doi:10.7910/DVN/DBW86T).
2. `python prepare_isic2019.py --root /path/to/isic2019 --ham-meta /path/to/HAM10000_metadata`
   writes `isic_manifest.csv` and `isic224.npy` (24,502 images, 6 sources).
3. `python pilot.py --exp natural --reps 3`
   `python pilot.py --exp star --bridges 50,-1 --reps 3`
   `python pilot.py --exp loso --reps 1 --methods erm,balanced,dann,sitenorm,gsn,gsn_bal`
4. `python summarize.py results_natural.jsonl results_star.jsonl results_loso.jsonl`

`results/` holds the per-run results reported in the paper (one line per trained model).
`python pilot.py --synthetic --exp chain --reps 2 --max_epochs 25` runs a CPU check on synthetic images in under a minute.
