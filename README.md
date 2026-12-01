![Teaser](assets/Teaser.jpg)

<h1 align="center">Toward Real-world Infrared Image Super-Resolution: A Unified Autoregressive Framework and Benchmark Dataset</h1>

[Yang Zou](mailto:archerv2@mail.nwpu.edu.cn), [Jun Ma](mailto:junma.work812@gmail.com), [Zhidong Jiao](mailto:jiaozhidong97@gmail.com), [Xingyuan Li](mailto:xingyuan_lxy@163.com), Zhiying Jiang, and Jinyuan Liu, "Toward Real-world Infrared Image Super-Resolution: A Unified Autoregressive Framework and Benchmark Dataset", CVPR 2026 Highlight

<div>
<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Zou_Toward_Real-world_Infrared_Image_Super-Resolution_A_Unified_Autoregressive_Framework_and_CVPR_2026_paper.pdf"> <img src="https://img.shields.io/badge/CVPR-2026-4b44ce" alt="CVPR 2026"></a>
<a href="https://github.com/JZD151/Real-IISR" target='_blank' style="text-decoration: none;"><img src="https://visitor-badge.laobi.icu/badge?page_id=JZD151/Real-IISR"></a>
<a href="https://github.com/JZD151/Real-IISR/stargazers" target='_blank' style="text-decoration: none;"><img src="https://img.shields.io/github/stars/JZD151/Real-IISR?style=social"></a>
</div>

## :rocket: Updates 
[2026-3-10] Our training code and inference code is now available.🎊🎊🎊

[2026-3-6] You can find our paper [here](https://openaccess.thecvf.com/content/CVPR2026/papers/Zou_Toward_Real-world_Infrared_Image_Super-Resolution_A_Unified_Autoregressive_Framework_and_CVPR_2026_paper.pdf). ⭐️⭐️⭐️

[2026-3-4] Our dataset is now available.🔥🔥🔥 

[2026-2-21] Our paper has been accepted by CVPR 2026. The code and dataset have been officially released.🎉🎉🎉

<h2> <p align="center">💾 FLIR-IISR Dataset 💾</p> </h2>

## :open_book: Dataset Details 

### Download [![](https://img.shields.io/badge/GoogleDrive-4285F4?style=&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/160kKxHLxzZWXKILFLncoWRhB33SriWCP/view?usp=sharing) [![](https://img.shields.io/badge/Huggingface-FFD21E?style=&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/yuanzsz/FLIR-IISR/tree/main) [![](https://img.shields.io/badge/BaiduNetdisk-06A7FF?style=&logo=baidu&logoColor=white)](https://pan.baidu.com/s/1oysR3x-BCCLrd992Wq6Upw?pwd=FLIR)

### Composition ($1457$ pairs)

- **Scene labels ($12$ categories)**:
  -  person ($309$), bicycle ($22$), motorcycle ($27$), tricycle ($13$), car ($234$), bus ($5$) plane ($54$), statue ($157$), regular object ($248$), building ($706$), road ($132$), and complex scene ($401$).
- **Degradation labels**:
  - Optical blur ($1305$);  Motion blur ($152$).

- **Total number of image pairs**: $1457$

- **Image size**: $1024 \times 768$

### Training and Test Splits

The FLIR-IISR dataset contains 1,457 image pairs. We use 1,192 pairs for
training and 265 pairs for testing. Each pair appears in exactly one split.

| Split | Image pairs | File list |
| --- | ---: | --- |
| Training | 1,192 | [train.txt](./splits/train.txt) |
| Test | 265 | [test.txt](./splits/test.txt) |

Each line in a split file identifies one image pair by its filename in the
`LR` directory (e.g., `000001.bmp`).

### Preview

---
Scene labels:
<table align="center">
<tr>
<td align="center">
<img src="assets/figures/Person.bmp" width="240"><br>
person (309)
</td>
<td align="center">
<img src="assets/figures/Bicycle.bmp" width="240"><br>
bicycle (22)
</td>
<td align="center">
<img src="assets/figures/Motorcycle.bmp" width="240"><br>
motorcycle (27)
</td>
<td align="center">
<img src="assets/figures/Tricycle.bmp" width="240"><br>
tricycle (13)
</td>
</tr>

<tr>
<td align="center">
<img src="assets/figures/Car.bmp" width="240"><br>
car (234)
</td>
<td align="center">
<img src="assets/figures/Bus.bmp" width="240"><br>
bus (5)
</td>
<td align="center">
<img src="assets/figures/Plane.bmp" width="240"><br>
plane (54)
</td>
<td align="center">
<img src="assets/figures/Statue.bmp" width="240"><br>
statue (157)
</td>
</tr>

<tr>
<td align="center">
<img src="assets/figures/Regular object.bmp" width="240"><br>
regular object (248)
</td>
<td align="center">
<img src="assets/figures/Building.bmp" width="240"><br>
building (706)
</td>
<td align="center">
<img src="assets/figures/Road.bmp" width="240"><br>
road (132)
</td>
<td align="center">
<img src="assets/figures/Complex Scene.bmp" width="240"><br>
complex scene (401)
</td>
</tr>
</table>

Degradation labels:
<table align="center">
<tr>
<td align="center">
<img src="assets/figures/Optical_blur1.bmp" width="240"><br>
Optical blur (1305)
</td>
<td align="center">
<img src="assets/figures/Optical_blur2.bmp" width="240"><br>
Optical blur (1305)
</td>
<td align="center">
<img src="assets/figures/Motion_blur1.bmp" width="240"><br>
Motion blur (152)
</td>
<td align="center">
<img src="assets/figures/Motion_blur2.bmp" width="240"><br>
Motion blur (152)
</td>
</tr>
</table>

---

<h2> <p align="center">📦 Real-IISR 📦</p> </h2>

![Pipeline](assets/Pipeline.jpg)

## ⚙️ Dependencies

```
git clone https://github.com/JZD151/Real-IISR.git
cd Real-IISR

conda create -n Real-IISR python=3.10
conda activate Real-IISR
pip install -r requirements.txt
pip install flash_attn-2.7.4.post1 --no-build-isolation
```

## 🔧 Training

1. Download the pretrained [VQVAE](https://huggingface.co/qyp2000/VARSR/resolve/main/VQVAE.pth?download=true) and [VARSR](https://huggingface.co/qyp2000/VARSR/resolve/main/VARSR.pth?download=true) models, and place them in the ./checkpoints directory.
2. Download the FLIR-IISR dataset and extract it.

```
python train.py --batch_size 4 --ep 20 --fp16 1 --tblr 5e-5 --alng 1e-4 --wpe 0.01 --fuse 0 --exp_name Real-IISR
```

## 🔨 Testing
> **Note:** We provide sample inputs for inference. For evaluation, we extracted random crops from the test images and grouped them by scene category.
1. Download the pretrained model from [百度网盘](https://pan.baidu.com/s/1Ke5ug9y4j-TkGhdss5J-NQ?pwd=1050) / [HuggingFace](https://huggingface.co/datasets/yuanzsz/FLIR-IISR/tree/main) , and place it in the ./checkpoints directory.

```
python test.py
```

## 📎 Citation
```
@inproceedings{zou2026toward,
  title={Toward real-world infrared image super-resolution: A unified autoregressive framework and benchmark dataset},
  author={Zou, Yang and Ma, Jun and Jiao, Zhidong and Li, Xingyuan and Jiang, Zhiying and Liu, Jinyuan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={16365--16375},
  year={2026}
}
```

## 📫 Contact

If you have any questions, feel free to contact us through <code style="background-color: #f0f0f0;">archerv2@mail.nwpu.edu.cn</code>.

## 💡 Acknowledgements

Our codes are based on [VAR](https://github.com/FoundationVision/VAR), [VARSR](https://github.com/quyp2000/VARSR), thanks for their contribution.
