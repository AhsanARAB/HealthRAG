# MedQuAD download

The knowledge base is built from MedQuAD (Ben Abacha and Demner-Fushman, 2019), CC BY 4.0.

```
git clone https://github.com/abachaa/MedQuAD.git dataset/MedQuAD
git -C dataset/MedQuAD checkout 577bd37          # version used in this project
python -m src.build_kb --medquad dataset/MedQuAD --out data
```

The processed files are already in `data/`, so this step is only needed to rebuild them.
Answers of the three MedlinePlus collections (A.D.A.M., Drugs, Herbs and Supplements) were removed by the
dataset authors for copyright reasons, so the nine other collections are used.
