# Public Datasets

Four publicly available datasets are used in this study. They are not redistributed with this repository; please download them from their official sources below.

| Dataset | Task | Official source | Citation |
|---|---|---|---|
| **ISIC 2018** | Skin lesion segmentation | [challenge.isic-archive.com/landing/2018/45/](https://challenge.isic-archive.com/landing/2018/45/) | Codella et al. (2019), arXiv:1902.03368 |
| **ISIC 2017** | Skin lesion segmentation | [challenge.isic-archive.com/landing/2017/42/](https://challenge.isic-archive.com/landing/2017/42/) | Codella et al. (2018), arXiv:1710.05006 |
| **DRIVE** | Retinal vessel segmentation | [www.isi.uu.nl/Research/Databases/DRIVE/](https://www.isi.uu.nl/Research/Databases/DRIVE/) | Staal et al. (2004), IEEE TMI 23(4):501–509 |
| **Kvasir-SEG** | Polyp segmentation | [datasets.simula.no/kvasir-seg/](https://datasets.simula.no/kvasir-seg/) | Jha et al. (2020), MMM, arXiv:1911.07069 |

## Download notes

- **ISIC**: the general data page is [challenge.isic-archive.com/data/](https://challenge.isic-archive.com/data/); the two links above are the Task-1 (lesion segmentation) pages of the 2017/2018 challenges, which are still valid ("closed" but downloadable).
- **DRIVE**: original site (University Medical Center Utrecht / Image Sciences Institute). A mirror is available at [drive.grand-challenge.org](https://drive.grand-challenge.org/).
- **Kvasir-SEG**: direct download from the Simula page (1000 polyp images + masks).

## Splits used in this paper

| Dataset | Train | Test | Target |
|---|---|---|---|
| ISIC 2018 | 1,886 | 808 | Skin lesion |
| ISIC 2017 | 1,500 | 650 | Skin lesion |
| DRIVE | 20 | 20 | Vessel |
| Kvasir-SEG | 800 | 200 | Polyp |

The ISIC splits are our 70/30 re-splits of the publicly annotated images; DRIVE uses the official 20/20 split; Kvasir-SEG uses 800/200. All images are resized to 256×256.

## References

1. Codella N., et al. *Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC).* arXiv:1902.03368, 2019.
2. Codella N., et al. *Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI).* arXiv:1710.05006, 2018.
3. Staal J., et al. *Ridge-based vessel segmentation in color images of the retina.* IEEE Transactions on Medical Imaging, 23(4):501–509, 2004.
4. Jha D., et al. *Kvasir-SEG: A Segmented Polyp Dataset.* In MultiMedia Modeling (MMM), 2020. arXiv:1911.07069.
