# Dataset — CIC-IDS2017

## Download Instructions

### Option 1 — Official Source (Recommended)
1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
2. Fill in the request form
3. Download the CSV files (MachineLearningCSV.zip)
4. Extract into this `data/raw/` folder

### Option 2 — Kaggle Mirror (Easier)
1. Visit: https://www.kaggle.com/datasets/cicdataset/cicids2017
2. Download all CSV files
3. Place them in `data/raw/`

---

## Expected Folder Structure After Download

```
data/
├── raw/
│   ├── Monday-WorkingHours.pcap_ISCX.csv
│   ├── Tuesday-WorkingHours.pcap_ISCX.csv
│   ├── Wednesday-workingHours.pcap_ISCX.csv
│   ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
│   ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
│   ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
│   ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
│   └── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── processed/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

---

## Dataset Statistics

| Class           | Samples   | % of Total |
|-----------------|-----------|------------|
| Benign          | 2,273,097 | 80.3%      |
| DoS Hulk        | 231,073   | 8.2%       |
| DDoS            | 128,027   | 4.5%       |
| DoS GoldenEye   | 10,293    | 0.4%       |
| FTP Patator     | 7,938     | 0.3%       |
| SSH Patator     | 5,897     | 0.2%       |
| Botnet ARES     | 1,956     | 0.07%      |
| Web Attacks     | 2,180     | 0.08%      |
| Infiltration    | 36        | 0.001%     |
| Heartbleed      | 11        | 0.0004%    |

---

## Citation

```bibtex
@inproceedings{sharafaldin2018cicids2017,
  title     = {Toward Generating a New Intrusion Detection Dataset
               and Intrusion Traffic Characterization},
  author    = {Sharafaldin, Iman and Lashkari, Arash Habibi
               and Ghorbani, Ali A.},
  booktitle = {Proc. 4th Int. Conf. Inf. Syst. Secur. Privacy (ICISSP)},
  pages     = {108--116},
  year      = {2018}
}
```
