# Published results of the article

Tables 1 and 2 of the article, transcribed: average PSNR (dB) / SSIM and run time
(seconds) on the four image banks Set5, Set14, BSD100 (B-100) and Urban100 (U-100) for
x2 and x3. The values of the competing methods are those the article reports from their
original papers.

| File | Table | Content |
|---|---|---|
| [`table1_x2.csv`](table1_x2.csv) | Table 1 | x2: PSNR, SSIM, seconds, seven methods, four image banks |
| [`table2_x3.csv`](table2_x3.csv) | Table 2 | x3: the same for x3 |

Columns: `image_bank, method, scale, psnr_db, ssim, seconds`.

| Column of the article | Method |
|---|---|
| [3] | A. Khalili Sadaghiani, B. Forouzandeh, "Image interpolation based on 2D-DWT and HDP-HMM", *Pattern Analysis and Applications* 25 (2022) |
| [16] | Y. Hu, J. Li, Y. Huang, X. Gao, "Channel-wise and spatial feature modulation network for single image super-resolution" (CSFM), *IEEE TCSVT* 30 (2019) |
| [17] | Z. Li et al., "Feedback network for image super-resolution" (SRFBN), *CVPR* 2019 |
| [18] | C. Tian et al., "Coarse-to-fine CNN for image super-resolution" (CFSRCNN), *IEEE TMM* 23 (2020) |
| [19] | R. Lan et al., "Cascading and enhanced residual networks for accurate single-image super-resolution" (CERN), *IEEE TCYB* 51 (2021) |
| [20] | J. Li et al., "Multi-scale residual network for image super-resolution" (MSRN), *ECCV* 2018 |
| Pro. | the HDP-CPP method of the article |

The measurements of this repository's implementation on the same four image banks are in
[`results/`](../results) and [docs/05_experiments_and_ablation.md](../docs/05_experiments_and_ablation.md).
