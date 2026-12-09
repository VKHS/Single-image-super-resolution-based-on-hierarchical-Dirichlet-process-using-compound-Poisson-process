# Images

## Redistributable test images (`test_images/`)

Sixteen 8-bit grey images used by the walkthrough, the figures, the per-image tables and the tests:
fourteen images of the scikit-image sample collection (`skimage.data`, converted with BT.601
luma) and two synthetic charts. Colour versions of seven photographs are in
[`test_images/color/`](test_images/color) for the colour command-line mode.

| Image | Size (W × H) | Content | Source | Terms |
|---|---|---|---|---|
| `camera` | 512 × 512 | photographer on a field | `skimage.data.camera` | CC0 |
| `astronaut` | 512 × 512 | portrait, flag, fabric | `skimage.data.astronaut` (NASA) | public domain |
| `chelsea` | 448 × 288 | cat (fur, whiskers) | `skimage.data.chelsea` | CC0 |
| `coffee` | 592 × 400 | cup on a table | `skimage.data.coffee` | CC0 |
| `text` | 448 × 160 | handwriting on paper | `skimage.data.text` | public domain |
| `horse` | 400 × 320 | binary silhouette | `skimage.data.horse` (openclipart), inverted | CC0 |
| `brick` | 512 × 512 | brick wall (periodic texture) | `skimage.data.brick` | CC0 |
| `rocket` | 640 × 416 | launch pad at night | `skimage.data.rocket` (SpaceX) | public domain |
| `grass` | 512 × 512 | grass texture | `skimage.data.grass` | CC0 |
| `gravel` | 512 × 512 | gravel texture | `skimage.data.gravel` | CC0 |
| `coins` | 384 × 288 | coins | `skimage.data.coins` (Brooklyn Museum) | no known copyright restrictions |
| `ihc` | 512 × 512 | stained tissue | `skimage.data.immunohistochemistry` | no known copyright restrictions |
| `retina` | 512 × 512 | fundus photograph crop | `skimage.data.retina` | CC0 |
| `hubble` | 512 × 512 | deep-field crop | `skimage.data.hubble_deep_field` | public domain (NASA) |
| `zoneplate` | 256 × 256 | circular zone plate | generated | MIT (this repository) |
| `siemens` | 256 × 256 | 36-spoke Siemens star | generated | MIT (this repository) |

## Image banks of the article (`external/`, fetched)

The training image bank and the four benchmark image banks of Tables 1–2 are not redistributed
here. `python python/scripts/fetch_data.py` copies them from public GitHub mirrors (partial, sparse
git checkout: only the HR images are downloaded) into `data/external/` (ignored by git):

| Folder | Images | Source | Use |
|---|---|---|---|
| `external/T91/` | 91 | T91 (Yang et al., 2010), `github.com/tegg89/SRCNN-Tensorflow`, `Train/` | training image bank |
| `external/benchmarks/Set5/` | 5 | Set5 (Bevilacqua et al., 2012), `github.com/jbhuang0604/SelfExSR`, `data/Set5/image_SRF_2/*_HR.png` | test |
| `external/benchmarks/Set14/` | 14 | Set14 (Zeyde et al., 2010), same repository | test |
| `external/benchmarks/BSD100/` | 100 | BSD100, the 100 test images of BSD300 (Martin et al., 2001), same repository | test |
| `external/benchmarks/Urban100/` | 100 | Urban100 (Huang et al., 2015), same repository, `data/Urban100/image_SRF_4/*_HR.png` (full resolution, 1024 pixels wide) | test |

**Training image bank.** "A very small image-bank of less than thirty high-resolution and
low-resolution images" (abstract): $`J = 28`$ T91 images at evenly spaced positions of the natural
order `t1 … t66, tt1 … tt27` (`datasets.gallery_files`); each HR image is the BT.601 luma, rounded
to 8 bits and cropped to a multiple of $`s^2`$, and its LR partner is the degraded image rounded to
8 bits. The 28 files are listed in `models/training_report.json`.

**Benchmark protocol.** HR luma (rounded), cropped to a multiple of $`s`$; LR = degradation rounded to
8 bits; PSNR and SSIM on the luma with an $`s`$-pixel border excluded (the protocol of the
super-resolution literature). One Set14 image (`img_003`) is stored as a grey image; it is replicated
to three channels before the luma conversion, as the MATLAB evaluation code does.
