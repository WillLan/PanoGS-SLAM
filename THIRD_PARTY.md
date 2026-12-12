# Third-party materials

[Apache-2.0](LICENSE) covers the authors' original software in this repository. The manuscript, figures, videos, datasets, model files and external source trees have separate terms. Review the upstream terms before using or redistributing them. The software license does not grant a license to those materials.

## Models and software

- [PanoVGGT](https://github.com/YijingGuo-June/PanoVGGT#license) provides the panoramic backbone and training framework. The release uses a fine-tuned checkpoint. Retain the upstream [MIT notice](https://github.com/YijingGuo-June/PanoVGGT/blob/main/LICENSE) with applicable copies.
- [LightGlue](https://github.com/cvg/LightGlue#license) provides the SuperPoint wrapper. **SuperPoint has separate restrictions**, including its inference file and parameters. Review the [Magic Leap license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) before obtaining those files from upstream. The project weight archive excludes both external matchers.
- [SphereGlue](https://github.com/vishalsharbidar/SphereGlue) supplies the spherical matching network and separate SuperPoint-variant checkpoint. Use the pinned source checkout and the [matching safetensors file](https://huggingface.co/vismatch/superpoint-sphereglue/tree/8cf82a6b7c13871595a938bdcbb761fbc8756ff3). The model card lists a separate license.
- [gsplat360](https://github.com/zcq15/gsplat360), [gsplat](https://github.com/nerfstudio-project/gsplat) and [GLM](https://github.com/g-truc/glm) supply the Gaussian rasterization stack.
- [Wid3R](https://github.com/jdk9405/Wid3R) provides training data utilities. [LPIPS](https://github.com/richzhang/PerceptualSimilarity) and TorchVision may download their own evaluation or feature weights on first use.

## Data and media

Training uses PAR / AirSim360, UE58 and [Holo360D](https://huggingface.co/datasets/ouou123/Holo360D) for the backbone and adapter. The Gaussian head and refiner use Holo360D training scenes and Omni360-Scene. Holo360D specifies CC BY-NC 4.0 for the dataset. Obtain datasets directly from their owners. Check permissions for each source and any derived models before distribution or commercial use.

The paper and its figures are by Lan et al. The project page contains accelerated replays of estimated Gaussian maps with cutaway views, an input panorama, a spherical camera marker and trajectory overlays. The interactive maps and previews are spatially cropped, quantized reconstructions, with a subset of the Gaussians and view-independent colors. Their timelines include downsampled input panoramas. The following terms apply to the respective media separately from the source code.

- Barbershop Interior (Blender Foundation) and Pavillion (Blender Demo, non-egocentric sequence) via [OB3D](https://github.com/gsisaoki/Omnidirectional_Blender_3D_Dataset), Ito et al. The adapted Barbershop clip, poster and Pavillion map and preview are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- O_lion and I_bypath, RaR, Li et al., [SPaGS](https://doi.org/10.1111/cgf.70171). The original authors retain their rights in the source imagery. Contact the dataset owners for reuse terms.
- Indoor_002, Indoor_007 and Outdoor_001 from [Holo360D](https://huggingface.co/datasets/ouou123/Holo360D). The adapted maps and previews are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

No dataset archives are bundled.

The released visual vocabulary is transductive. It was trained on SuperPoint descriptors from 2,749 images drawn from RaR and OB3D, including evaluation domains. The retrieval vocabulary and its IDF weights are separate from the learned Gaussian head and refiner. This limits claims about unseen-image generalization. For a strictly disjoint evaluation, fit the vocabulary on a separate training corpus and report the resulting configuration separately.
