# Dataset access and preparation

Raw manuscript datasets are kept outside Git. Viewing reports or validating the published predictions does not require downloading them.

## Nuremberg Letterbooks

Obtain the dataset from [Zenodo 13881575](https://zenodo.org/records/13881575) and cite its authors. It is licensed under CC BY 4.0. Preserve the images and PAGE XML labels, then place or link them under `datasets/nuremberg`.

The original BoXX data live under `/HDD2/esulutas/datasets/nuremberg/{images,labels}`. After cloning, from the repository root on Linux:

```bash
ln -s /HDD2/esulutas/datasets/nuremberg datasets/nuremberg
```

Create this link only when `datasets/nuremberg` does not already exist. Existing public split manifests are under [splits](../splits/); the development splits are under [Nuremberg-9 docs](../nuremberg-9/docs/).

## Specchieri MarVen

The [dataset publication](https://iris.unive.it/handle/10278/5045122) describes the source collection. The experiment uses the labelled subset already obtained on BoXX, not every page in the collection. Source: `/home/esulutas/handwriter-id/datasets/marven`, copied to `/home/esulutas/churro-nuremberg-comparison/datasets/marven`.

Keep the released directory layout intact, including `LineLevelDataset/Style0/lines` and `Style1/lines`, their same-stem TXT transcriptions, page images and PAGE XML. `Style0` maps to Writer A; `Style1` maps to Writer B. `General/lines` duplicates those labelled lines and must not be added as extra samples. The preparation script discovers and matches the source images/XML as described in [MarVen methods](../marven/METHODS.md).

Expected labelled subset: **80 distinct pages, 3,450 lines**, with 1,056 Writer A lines and 2,394 Writer B lines. One page contains both writers. The collection-level paper's page total is not the size of this labelled experiment.

Keep raw source files under `datasets/marven/`. Use [the tracked page manifest](../marven/results/split/split.json) and [metadata](../marven/results/split/metadata.json) to check a regenerated split. The exact source snapshot hash is recorded in that metadata. Obtain raw data from the provider under its terms; the repository contains derived report examples, not a separately relicensed raw dataset.

[Reproduction commands](../docs/REPRODUCIBILITY.md)
