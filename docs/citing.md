# Citing

TT-Cryo runs other people's methods. If you publish results made with it, please cite the papers behind the stages
you used. Every DOI below was checked against the publisher record.

## RELION (classification, ab-initio, 3D refinement)

- Scheres SHW. RELION: Implementation of a Bayesian approach to cryo-EM structure determination. *J Struct Biol*
  180, 519-530 (2012). [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Burt A, et al. An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio* 14,
  1788-1804 (2024). [doi:10.1002/2211-5463.13873](https://doi.org/10.1002/2211-5463.13873)

## Blush regularization (`blush`, `refine --blush`)

- Kimanius D, et al. Data-driven regularization lowers the size barrier of cryo-EM structure determination.
  *Nat Methods* 21, 1216-1221 (2024). [doi:10.1038/s41592-024-02304-8](https://doi.org/10.1038/s41592-024-02304-8)
- Code reference: [`3dem/relion-blush`](https://github.com/3dem/relion-blush) (MIT License).
- Weights: Zenodo records [10072731](https://zenodo.org/records/10072731) (`blush_v1.0`) and
  [17938327](https://zenodo.org/records/17938327) (`blush_amy-v1.0`, `blush_amy-v1.0-lsd`) (CC BY 4.0).

## Class ranking (`rank`)

- Kimanius D, et al. New tools for automated cryo-EM single-particle analysis in RELION-4.0. *Biochem J* 478,
  4169-4185 (2021). [doi:10.1042/BCJ20210708](https://doi.org/10.1042/BCJ20210708)
- Weights: Kimanius D, Scheres S. ClassRanker model weights for RELION, Zenodo record
  [14618982](https://zenodo.org/records/14618982) (CC BY 4.0).

## Particle picking and denoising (`pick`, `denoise`)

- Bepler T, et al. Positive-unlabeled convolutional neural networks for particle picking in cryo-electron
  micrographs. *Nat Methods* 16, 1153-1160 (2019). [doi:10.1038/s41592-019-0575-8](https://doi.org/10.1038/s41592-019-0575-8)
- Bepler T, et al. Topaz-Denoise: general deep denoising models for cryoEM and cryoET. *Nat Commun* 11, 5208
  (2020). [doi:10.1038/s41467-020-18952-1](https://doi.org/10.1038/s41467-020-18952-1)

## Motion correction (`motioncorr`)

TT-Cryo's motion correction follows MotionCor3, which has no paper of its own. Cite MotionCor2 and link the
[MotionCor3 repository](https://github.com/czimaginginstitute/MotionCor3). Dose weighting follows Grant and
Grigorieff.

- Zheng SQ, et al. MotionCor2: anisotropic correction of beam-induced motion for improved cryo-electron
  microscopy. *Nat Methods* 14, 331-332 (2017). [doi:10.1038/nmeth.4193](https://doi.org/10.1038/nmeth.4193)
- Grant T, Grigorieff N. Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction
  of rotavirus VP6. *eLife* 4, e06980 (2015). [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)

## CTF estimation (`preprocess`)

`preprocess` calls whichever CTFFIND binary you have installed, through RELION's wrapper. Cite the version you ran.

- CTFFIND5: Elferich J, et al. CTFFIND5 provides improved insight into quality, tilt, and thickness of TEM
  samples. *eLife* 13, RP97227 (2024). [doi:10.7554/eLife.97227](https://doi.org/10.7554/eLife.97227)
- CTFFIND4: Rohou A, Grigorieff N. CTFFIND4: Fast and accurate defocus estimation from electron micrographs.
  *J Struct Biol* 192, 216-221 (2015). [doi:10.1016/j.jsb.2015.08.008](https://doi.org/10.1016/j.jsb.2015.08.008)

## Bayesian polishing and CTF refinement (`polish`, `ctf-refine`)

- Zivanov J, Nakane T, Scheres SHW. A Bayesian approach to beam-induced motion correction in cryo-EM
  single-particle analysis. *IUCrJ* 6, 5-17 (2019). [doi:10.1107/S205225251801463X](https://doi.org/10.1107/S205225251801463X)
- Zivanov J, et al. New tools for automated high-resolution cryo-EM structure determination in RELION-3. *eLife*
  7, e42166 (2018). [doi:10.7554/eLife.42166](https://doi.org/10.7554/eLife.42166)
- Zivanov J, Nakane T, Scheres SHW. Estimation of high-order aberrations and anisotropic magnification from
  cryo-EM data sets in RELION-3.1. *IUCrJ* 7, 253-267 (2020). [doi:10.1107/S2052252520000081](https://doi.org/10.1107/S2052252520000081)

## Public datasets

If you reuse the benchmark data, cite the archive and the paper behind each entry (listed in
[benchmarks.md](benchmarks.md#datasets)).

- Iudin A, et al. EMPIAR: the Electron Microscopy Public Image Archive. *Nucleic Acids Res* 51, D1503-D1511
  (2023). [doi:10.1093/nar/gkac1062](https://doi.org/10.1093/nar/gkac1062)
