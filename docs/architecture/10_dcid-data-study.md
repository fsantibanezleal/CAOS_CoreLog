# The DCID data study and the contiguous-block split

This unit measures the public Drill Core Image Dataset (DCID; Li et al. 2025, https://doi.org/10.1016/j.petsci.2025.04.013)
before any model is trained on all of it, and fixes the split every model of CoreLog is evaluated on. Each number on this
page is read from `data/derived/dcid/measure.json`, written by the study run below; the split is
`data/derived/dcid/splits.json`.

## 1. What was measured and how

The archive is read in place from the data root, never copied into the repository:

```
cd data-pipeline
python -m pipeline.science.dcid_study features --zip <data root>/dcid/DCID.zip --cache <data root>/dcid/study
python -m pipeline.science.dcid_study study --cache <data root>/dcid/study
```

(`CORELOG_DCID_ZIP` and `CORELOG_DCID_CACHE` replace the two arguments.) The archive is the publisher's file:
3,819,926,174 bytes, SHA-256 `dd9672224c1da3aaa2d6b0c684deb67c1c9a76f1b26b40f86ee40ff13146d61f`, equal to the
`X-Linked-ETag` of `https://huggingface.co/datasets/168sir/drill-core-image-dataset/resolve/main/DCID.zip` (repository
commit `fd8bc79`). The feature pass reads every image once and keeps, per image:

- the SHA-256 of its bytes (exact duplicates);
- a 64-bit perceptual hash: the 8 x 8 low-frequency block of the two-dimensional DCT-II of the 32 x 32 grey image,
  thresholded at its median, so that two images at Hamming distance $d_H(h_a, h_b) \le 8$ are called near-duplicates;
- the mean and standard deviation of each RGB channel;
- a 2,048-dimensional ResNet-50 embedding (torchvision `IMAGENET1K_V2`, global average pool), L2-normalised, so that the
  similarity of two images is the cosine $s(a, b) = e_a^\top e_b$.

An image whose stored bytes fail the archive's CRC-32 is left out and named in the cache, never replaced. One image of the
published archive fails it: `DCID-512-35/train/28.Banded iron formation/28.Banded iron formation_410.jpg`. That class
therefore holds 799 training images instead of 800.

## 2. The facts

**Counts.** DCID-512-7 holds 35,000 images of 512 x 512 pixels, 5,000 per class, split by the publisher into 4,000
training and 1,000 test images per class. DCID-512-35 holds 35,000 images, 800 and 200 per class. Neither variant holds an
exact duplicate.

**The two variants share images.** 8,209 of the 35,000 DCID-512-7 images are byte-identical to a DCID-512-35 image. 2,599
of those sit on the other side of the other variant's split. The class map is fixed (for example 7-class Mudstone draws
from 35-class Mudstone and Brecciated mudstone; 7-class Granite from Granite and Fine-grained granite). **A model trained
or tuned on DCID-512-35's training side has seen part of DCID-512-7's test side**, and the reverse. CoreLog never combines
the two variants' published splits.

**Near-duplicates.** 123 pairs of DCID-512-7 images are perceptual-hash near-duplicates; 44 of the pairs cross the
published split, involving 22 test images.

**The published split is random over a source sequence.** No statement of the dataset's article, README or card says how
the 8:2 split was built (CoreLog's research dossier, D1). The data says it:

- The cosine of a test image to its nearest training image is distributed as the cosine of a training image to its nearest
  other training image (medians 0.9412 and 0.9408; Kolmogorov-Smirnov statistic 0.0098; one-sided Mann-Whitney
  $p = 0.35$). A split that kept a source apart would put test images farther away.
- The file index carries the source order. Images one index apart have a mean cosine above that of random pairs of the
  class in every class, and the excess decays with the index lag (`lag_similarity`): Gray siltstone falls to the random
  level (0.665) by a lag of 50 training indices, Red sandstone stays above it (0.7982) until a lag between 500 and 1,000.
- Test image $j$ of $n$ sits where training image $j\,m/n$ of $m$ sits. The nearest training image of a test image falls
  within 100 training indices of that place for 29.7 to 52.2 percent of the test images per class, against 4.9 percent by
  chance (`alignment`).

The split therefore took about one image in five from each class's ordered sequence of crops. Crops next to each other
along the core land on both sides.

## 3. The contiguous-block split

Each class's 5,000 images are put back in their source order by the rank

$$
r_i = \operatorname{rank}\left(\frac{\mathrm{idx}_i - 1/2}{n_{\mathrm{side}(i)}}\right),
$$

which interleaves the two published sides by relative position. The sequence is cut into $K \cdot B = 10$ contiguous
blocks of 500 images ($K = 5$ folds, $B = 2$ blocks per fold); block $b$ is tested in fold $b \bmod K$, so every image is
tested exactly once and the two test blocks of a fold lie far apart. An image within $g = 200$ ranks of a test block joins
neither side (the guard), and so does a training image whose perceptual hash is a near-duplicate of a test image of the
fold, wherever it sits (139 such moves over the five folds). Each fold tests 7,000 images and trains on 22,369 to 23,774.

The guard of 200 ranks covers the alignment's uncertainty: if the publisher drew the test side at random, the place of
test image $j$ in the merged sequence wanders by a binomial standard deviation of at most
$\sqrt{5000 \cdot 0.2 \cdot 0.8} \approx 28$ test images, about 140 ranks. It does not remove every long-range
similarity: in Red sandstone and Granite the excess over random pairs persists past 500 training indices, as in a long
interval of one rock, and part of that rides across any split of one sequence.

`splits.json` records both splits as id lists: for each class and published side, one string per fold over the file
indices $1 \ldots n$, `T` train, `E` test, `G` guard; the published split is the side itself. The tests in
`tests/test_dcid_study.py` check that every image is tested once and that no training image lies within the guard of a
test image, on the committed file and on planted sequences, and that the check fails without the guard.

## 4. What the split changes

A nearest-neighbour reader (the class of the nearest training embedding; nothing is trained) measures how much an
evaluation is helped by near copies in the training set (`block_split.nearest_neighbour_reader`):

| split | accuracy | median cosine to the nearest training image |
|---|---|---|
| published (28,000 train, 7,000 test) | 0.9970 | 0.9412 |
| random five folds, each with the block fold's training size | 0.9968 (0.9961 to 0.9980 per fold) | 0.9396 |
| contiguous blocks, five folds | 0.9903 (0.9860 to 0.9946 per fold) | 0.9290 |

Random folds of the same training size reproduce the published figures, so the drop is not the smaller training set: the
error triples (0.32 to 0.97 percent) once the neighbours along the core are kept out. The class most affected is Marble
(0.9772 under blocks). Every model of CoreLog's ladder is reported on the contiguous-block folds, with the published split
alongside for comparison with the literature, which uses it.

## 5. Limits

- The source order is inferred from the file index, which the publisher does not document; the alignment and the lag
  measurements support it, they do not prove which tray or borehole a crop came from.
- The labels are depth-interval descriptions propagated to every crop of the interval (article section 2.1); the study does
  not test them.
- The ResNet-50 embedding is ImageNet-trained; a near copy it does not see is not counted.
