# 各档位出图效果与速度评测

固定随机种子与生成参数，对比官方 9B 原生模型与各学生档位在 10 条提示词下的实际出图表现、特征相似度与运行耗时。

## 口径

| 项 | 值 |
|---|---|
| 出图模型 | `moss_image_sft_int8_convrot.safetensors`（int8） |
| VAE | `flux2-vae_small.safetensors` |
| 加速 | `MOSS-Image-SFT-4-steps.safetensors`，strength 1.0 |
| 采样 | 4 步，cfg 1.0，euler / sgm_uniform，seed 42 |
| 分辨率 | 1024×1024，`EmptyFlux2LatentImage` |
| 引导 | 无，全部评测均未使用 SkipLayerGuidance |
| 硬件 | RTX 4060 Laptop 8 GB / i9-12900HX / 32 GB |

矩阵档位包括 9B 教师基准、7 个 Qwen 学生档位与 Gemma3-270M LoRA；7 个 Qwen 学生档位覆盖 0.8B 与 2B 各自的 bf16、int8、w4a8 以及 4B w4a8。其中 0.8B（LoRA merged）档位使用 LoRA 联合训练后合并的主干权重，不再走文本 LoRA hook，2B 与 4B 使用原有线性投影适配器；Gemma3-270M LoRA 同样使用合并后的主干权重，均以原中文提示词评测喵。LFM2-350M LoRA 只支持英文，10 条提示词整体翻译为英文，图中文字也改为英文后单独评测，见文末专节喵。

## 提示词

共 10 条测试提示词，逐字输入编码器（编号与出图文件名 `01`~`10` 对应，括号内为 token 数）：

> 第 10 条取自常见排版测试用例，仅用于检验 627 token 的 JSON 解析与多目标排版渲染。

**1 · 基础能力（30 token）**

```
一只戴着草帽的橘猫坐在窗台上，背景是樱花，水彩风格，柔和光线
```

**2 · 专名（只给名字，25 token）**

```
蔚蓝档案的鬼方カヨコ蹲在巷子里喂流浪猫
```

**3 · 专名 + 外观（45 token）**

```
蔚蓝档案的鬼方カヨコ，黑长发、白色挑染、红瞳的少女，穿黑色制服，蹲在巷子里喂流浪猫，二次元插画风格
```

**4 · 世界知识（只给名字，19 token）**

```
蜜雪冰城的雪王站在店门口
```

**5 · 世界知识 + 外观（36 token）**

```
蜜雪冰城的雪王，白色雪人吉祥物，圆身，红围巾，金冠，火炬，站在奶茶店门口
```

**6 · 中文短文本（33 token）**

```
一块木牌上用楷书写着「猫娘咖啡」四个字，牌子挂在咖啡馆门口，白天，写实风格
```

**7 · 多格布局 + 指定台词（130 token）**

```
四格漫画，2x2 布局，主角是橘色头发的猫娘，穿女仆装。日式漫画风格，黑白线稿，每格有边框，每格都带白色对话气泡并写中文字：
第一格：她在揉面团，气泡写「今天一定要成功！」
第二格：烤箱冒烟，她惊讶，气泡写「咦？怎么冒烟了？」
第三格：她脸上沾满面粉很沮丧，气泡写「呜呜，又是这样……」
第四格：她端出焦黑的蛋糕但很开心，气泡写「焦了，但味道还行！」
```

**8 · 品牌 logo（不给外观，41 token）**

```
生成 DeepSeek 官方 logo，纯白背景，居中构图，扁平矢量风格，图形下方是黑色无衬线英文「deepseek」字样
```

**9 · 年代质感（84 token）**

```
2000 年的实拍照片：傍晚的老城区街道，几个穿宽腿牛仔裤和宽松短袖的年轻人在小卖部门口合影，背景有砖墙、老式自行车和电线杆，4:3 横幅构图，柯达胶卷质感，轻微颗粒与偏黄偏绿偏色，闪光灯直打成片，业余摄影随手拍的构图
```

**10 · 长结构化 JSON（627 token）**

```json
{"width":1280,"height":960,"bbox_coord_space":"abs","bbox_format":"xyxy","summary":{"meta":["smartphone photo","candid snapshot","campus street event"],"canvas":"single","caption":"阴天的老校区小路，浓密树荫下搭着蓝色遮阳帐篷，背景是红褐色砖墙宿舍楼，帐篷下是宣传摊位：上方一条红色横幅，中央一位黑长直女性站在折叠桌后，左右各立一块粉色宣传展板，前景两名男生背对镜头咨询，桌上放着白色检测仪器","palette":["#b81f22","#e8c8d8","#4a6a5a","#8a8175"]},"items":[{"label":"text","caption":"红色横幅，白色粗体大字","text":"捐精1L送5090显卡","bbox":[200,20,1180,175]},{"label":"text","caption":"横幅右下角的小字副标题","text":"——第三届大学生精英捐精公益","bbox":[400,178,1150,232]},{"label":"character","caption":"黑长直发年轻女性，金色发饰，白色蕾丝吊带连衣裙，站姿，面朝镜头","bbox":[480,340,800,960]},{"label":"object","caption":"左侧粉色宣传展板，白色边框","bbox":[30,300,430,700]},{"label":"text","caption":"左侧展板顶部的黑色标题，横排","text":"捐精知识科普","bbox":[240,310,420,348]},{"label":"object","caption":"右侧粉色竖版宣传海报，卡通女性插画","bbox":[970,330,1280,900]},{"label":"text","caption":"右侧海报上的竖排粉色标题","text":"捐精是你\n生命延续\n的纽带","bbox":[1000,360,1190,520]},{"label":"text","caption":"右侧海报副文案","text":"您的精液\n可能挽救一个家庭","bbox":[1000,530,1210,620]},{"label":"character","caption":"左侧年轻男生，背影，深色短袖，肩搭灰白毛巾，戴眼镜","bbox":[0,470,330,960]},{"label":"character","caption":"右侧年轻男生，侧脸，白色T恤，戴眼镜，低头看手机","bbox":[760,460,1050,960]},{"label":"object","caption":"折叠桌，白色检测仪器带小屏，散着传单与矿泉水瓶","bbox":[330,700,620,900]}]}
```

## 出图矩阵

每档 10 张图，按提示编号 01~10 排列（五列两行）。

| 档位 | 整档缩略 |
|---|---|
| 9B w4a8（基准） | ![](images/matrix/9b.webp) |
| 4B w4a8 | ![](images/matrix/4b-w4a8.webp) |
| 2B bf16 | ![](images/matrix/2b-bf16.webp) |
| 2B int8 | ![](images/matrix/2b-int8.webp) |
| 2B w4a8 | ![](images/matrix/2b-w4a8.webp) |
| 0.8B bf16 | ![](images/matrix/08b-bf16.webp) |
| 0.8B int8 | ![](images/matrix/08b-int8.webp) |
| 0.8B w4a8 | ![](images/matrix/08b-w4a8.webp) |
| 0.8B bf16（LoRA merged） | ![](images/matrix/qwen08b-lora-bf16.webp) |
| 0.8B int8（LoRA merged） | ![](images/matrix/qwen08b-lora-int8.webp) |
| 0.8B w4a8（LoRA merged） | ![](images/matrix/qwen08b-lora-w4a8.webp) |
| Gemma3-270M LoRA | ![](images/matrix/gemma3-270m-lora.webp) |

### 关键提示的六档对比

从左到右六列依次为 9B w4a8 基准、4B w4a8、2B w4a8、0.8B bf16、0.8B bf16（LoRA merged）与 Gemma3-270M LoRA，后两者均为 merged bf16 权重喵。

第 2 条（只给角色名「蔚蓝档案的鬼方カヨコ蹲在巷子里喂流浪猫」）：

![](images/compare/prompt-02.webp)

| 档位 | 画成什么 |
|---|---|
| 9B | 白发黑挑染、红瞳、双角、光环、黑外套——角色正确 |
| 4B | 有角和光环，但蓝瞳、无挑染——落进「蔚蓝档案」这个域，认错人 |
| 2B | 白发蓝瞳的普通少女，没有角也没有光环 |
| 0.8B bf16 | 金发蓝眼、白衬衫蓝裙——完全没识别，落回通用萌系 |
| 0.8B bf16（LoRA merged） | 银白短发猫耳、头顶墨镜、紫色光环、水手服书包、白尾逗橘猫——落入「蔚蓝档案」域并带光环，但仍不是鬼方カヨコ本体 |
| Gemma3-270M LoRA | 紫白长发猫耳紫瞳少女加一只红眼发光橘猫——画面完整但角色错误 |

第 4 条（只给品牌名「蜜雪冰城的雪王站在店门口」）：

![](images/compare/prompt-04.webp)

| 档位 | 画成什么 |
|---|---|
| 9B | 招牌「蜜雪冰城」、白胖雪人、金冠、红披风、冰淇淋火炬，身上还有竖排「蜜雪冰城」，全对 |
| 4B | 以上要素齐全，只少了身上的竖排字 |
| 2B | 招牌与金冠正确，但雪人变成了真的雪堆、披风变成红围巾、没有火炬 |
| 0.8B bf16 | 招牌写成「𠳨雪冰城」，雪王被画成穿龙袍的白胡子老者 |
| 0.8B bf16（LoRA merged） | 招牌「蜜雪冰城」正确，雪人戴冠、红围巾、树枝手，缺火炬、红披风与竖排字 |
| Gemma3-270M LoRA | 招牌写成「?雪冰城的雪王」错字，雪人戴蓝帽、没有金冠和火炬，画面完成但要素错 |

第 7 条（四格漫画 + 指定台词）：

![](images/compare/prompt-07.webp)

- 9B：2×2 四格与气泡中文基本准确。
- 0.8B bf16：四格存在但气泡出现重复乱句。
- 0.8B bf16（LoRA merged）：2×2 四格与画面干净，气泡大意接近但仍有「今天一定要大成功」「那么帽烟了」「味道好好」等偏差。
- Gemma3-270M LoRA：2×2 四格和画风很稳，气泡是伪中文，例如「今天我耍要成成?！」「噢！但么抱咽了了?」。
- 4B / 2B：见上方出图矩阵。

第 10 条（627 token 的长 JSON）：

![](images/compare/prompt-10.webp)

- 9B：红横幅、展板布局与文字基本正确。
- 0.8B bf16：主横幅写成「抬精1L送5090显件」并出现系统性错字。
- 0.8B bf16（LoRA merged）：整体布局齐全，主横幅写成「捐精1L送5090显片」，「显卡」写成了「显片」。
- Gemma3-270M LoRA：红帐篷、展板、人物、仪器布局齐全，但中文大面积伪字，主横幅写成「损金L搓5090显卡」一类。
- 4B / 2B：见上方出图矩阵。

补充观察：

- Qwen3.5-0.8B LoRA 的 bf16 / int8 / w4a8 三档 merged 观感基本同级：case04 招牌三档都能写对「蜜雪冰城」，但 case10 主横幅三档都把「显卡」写成「显片」；而在 text_lora hook 模式下挂 w4a8 底模时 case04 曾退化成「蜜雪冰王」，说明量化场景优先用 merged 文件更稳。
- Gemma3-270M LoRA 的构图、画风与画面完整性大多正常，主要问题是中文汉字普遍伪字形、专名和世界知识绑定不稳，case09 这种长描述还会内容跑偏，画成夜晚街头两人拥抱而不是老店门口合影。
- 只给名称时，0.8B bf16 完全落回通用萌系，Qwen3.5-0.8B LoRA 虽落入作品域并带光环但仍不是鬼方カヨコ本体；判据是出图，余弦只说明条件向量偏离。

## 条件向量矩阵

逐 token 余弦对教师 9B 计算，使用 MOSS 模板并只统计提示词正文对应的 token，按 tokenizer offsets 定位；`token 间余弦` 是同一段条件里不同 token 之间的平均余弦，越接近教师的 0.303 越好。0.8B（LoRA merged）与 Gemma3-270M LoRA 行为本轮按该口径重新计算，0.8B bf16 / int8 / w4a8 原有三行与 2B / 4B / 9B 行为此前测量结果；其中 relL2 与范数比的计算方式存在口径差异，跨行比较请以 cos 均值、cos 最小与 token 间余弦为准喵。

| 档位 | cos 均值 | cos 最小 | relL2 | 范数比 | token 间余弦 |
|---|---:|---:|---:|---:|---:|
| 9B w4a8 | 1.0000 | 1.0000 | 0.0000 | 1.000 | 0.303 |
| 0.8B bf16 | 0.8149 | 0.7640 | 0.830 | 1.062 | 0.401 |
| 0.8B int8 | 0.8146 | 0.7634 | 0.835 | 1.066 | 0.401 |
| 0.8B w4a8 | 0.8136 | 0.7633 | 0.780 | 1.021 | 0.396 |
| 0.8B bf16（LoRA merged） | 0.8058 | 0.7819 | 0.588 | 0.853 | 0.397 |
| 0.8B int8（LoRA merged） | 0.8056 | 0.7819 | 0.589 | 0.852 | 0.398 |
| 0.8B w4a8（LoRA merged） | 0.7995 | 0.7763 | 0.597 | 0.851 | 0.412 |
| Gemma3-270M LoRA | 0.7256 | 0.6983 | 0.693 | 0.820 | 0.439 |
| 2B bf16 | 0.8406 | 0.7924 | 0.697 | 1.011 | 0.386 |
| 2B int8 | 0.8405 | 0.7923 | 0.697 | 1.011 | 0.387 |
| 2B w4a8 | 0.8372 | 0.7862 | 0.720 | 1.020 | 0.386 |
| 4B w4a8 | 0.8638 | 0.8099 | 0.537 | 0.934 | 0.368 |

逐条余弦：

| 档位 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8B bf16 | 0.866 | 0.770 | 0.823 | 0.764 | 0.808 | 0.827 | 0.799 | 0.840 | 0.840 | 0.813 |
| 0.8B int8 | 0.865 | 0.769 | 0.822 | 0.763 | 0.808 | 0.826 | 0.800 | 0.840 | 0.840 | 0.813 |
| 0.8B w4a8 | 0.864 | 0.768 | 0.821 | 0.763 | 0.808 | 0.825 | 0.798 | 0.840 | 0.838 | 0.811 |
| 0.8B bf16（LoRA merged） | 0.880 | 0.793 | 0.836 | 0.782 | 0.812 | 0.858 | 0.782 | 0.844 | 0.834 | 0.800 |
| 0.8B int8（LoRA merged） | 0.880 | 0.792 | 0.836 | 0.782 | 0.812 | 0.858 | 0.782 | 0.843 | 0.834 | 0.800 |
| 0.8B w4a8（LoRA merged） | 0.874 | 0.786 | 0.831 | 0.777 | 0.806 | 0.856 | 0.776 | 0.836 | 0.829 | 0.793 |
| Gemma3-270M LoRA | 0.821 | 0.704 | 0.758 | 0.711 | 0.740 | 0.796 | 0.698 | 0.749 | 0.728 | 0.722 |
| 2B bf16 | 0.886 | 0.792 | 0.848 | 0.796 | 0.831 | 0.850 | 0.834 | 0.862 | 0.872 | 0.835 |
| 2B int8 | 0.886 | 0.792 | 0.847 | 0.796 | 0.831 | 0.851 | 0.834 | 0.861 | 0.872 | 0.834 |
| 2B w4a8 | 0.882 | 0.786 | 0.844 | 0.791 | 0.827 | 0.847 | 0.832 | 0.861 | 0.869 | 0.832 |
| 4B w4a8 | 0.901 | 0.821 | 0.871 | 0.810 | 0.862 | 0.872 | 0.865 | 0.884 | 0.892 | 0.861 |

说明：得分最低的是只给名称的第 2、4 条。余弦低只说明条件向量偏了，推不出「知识储备少」；真正的证据在出图上——4B 认得作品却认错人，0.8B 与 Gemma3-270M 也认不出专名。Gemma3-270M 的余弦整体更低，但出图构图与画风仍可正常完成。

## 耗时

### 纯编码

以下仅调用文本编码器，不含 ComfyUI 调度与 DiT 采样。

下表中纯编码是文本编码器权重驻留 GPU 时的单次前向耗时，不含模型加载、分词与采样喵。

| 档位 | 30 token 耗时 | 吞吐量 | 326 token 耗时 | 吞吐量 |
|---|---:|---:|---:|---:|
| 9B w4a8 | 84.2 ms | 356 tok/s | 118.6 ms | 2,749 tok/s |
| 0.8B bf16 | 47.3 ms | 634 tok/s | 47.0 ms | 6,936 tok/s |
| 0.8B int8 | 50.4 ms | 595 tok/s | 47.9 ms | 6,806 tok/s |
| 0.8B w4a8 | 68.2 ms | 440 tok/s | 65.6 ms | 4,970 tok/s |
| 0.8B bf16（LoRA merged） | 47.1 ms | 637 tok/s | 46.4 ms | 7,026 tok/s |
| 0.8B int8（LoRA merged） | 50.7 ms | 592 tok/s | 47.0 ms | 6,936 tok/s |
| 0.8B w4a8（LoRA merged） | 67.4 ms | 445 tok/s | 63.9 ms | 5,102 tok/s |
| Gemma3-270M LoRA | 33.8 ms | 888 tok/s | 34.3 ms | 9,504 tok/s |
| 2B bf16 | 45.7 ms | 656 tok/s | 43.8 ms | 7,443 tok/s |
| 2B int8 | 51.5 ms | 583 tok/s | 56.7 ms | 5,750 tok/s |
| 2B w4a8 | 65.3 ms | 459 tok/s | 62.7 ms | 5,199 tok/s |
| 4B w4a8 | 89.3 ms | 336 tok/s | 83.7 ms | 3,895 tok/s |

- 短序列（30 token）下计算耗时受固定调用开销影响较大，长序列（326 token）下尺寸差异更为明显；
- w4a8 量化因每层需执行反量化，在小模型纯编码阶段比 bf16 慢约 1.4 倍。

### 端到端耗时

以下为 ComfyUI 0.48.0 完整出图流程实测：每个档位先 `/free` 卸载模型，再按 10 条提示词顺序出图；冷态首次为第 1 条提示，热态统计为第 2~10 条提示喵。

| 档位 | 冷态首次 | 热态中位数 | 热态最快 |
|---|---:|---:|---:|
| 9B w4a8 | 11.0s | 6.0s | 5.6s |
| 4B w4a8 | 8.5s | 5.1s | 4.8s |
| 2B bf16 | 7.9s | 4.8s | 4.5s |
| 2B int8 | 7.3s | 4.3s | 4.1s |
| 2B w4a8 | 6.9s | 4.2s | 4.0s |
| 0.8B bf16 | 6.3s | 3.9s | 3.7s |
| 0.8B int8 | 5.7s | 3.8s | 3.6s |
| 0.8B w4a8 | 6.3s | 3.7s | 3.5s |
| 0.8B bf16（LoRA merged） | 8.3s | 3.8s | 3.6s |
| 0.8B int8（LoRA merged） | 5.5s | 3.8s | 3.6s |
| 0.8B w4a8（LoRA merged） | 5.6s | 3.8s | 3.5s |
| Gemma3-270M LoRA | 5.2s | 3.6s | 3.5s |

在 8GB 显存设备上，热态端到端包含文本编码、4 步采样与 VAE 解码，其中纯编码只占约 1%~2%；冷态首次额外包含文本编码器与 DiT 权重装入显存的时间喵。9B w4a8 热态中位数 6.0 秒，小模型降到 3.6~5.1 秒，节省的主要是加载与编码开销喵。

## 结论

1. **小模型的端到端优势主要在加载与编码**：热态下 9B w4a8 中位数 6.0 秒，4B w4a8 5.1 秒，0.8B（LoRA merged）与 Gemma3-270M LoRA 分别 3.8 秒与 3.6 秒；冷态首次 9B 为 11.0 秒，4B 8.5 秒，小模型 5.2~8.3 秒喵。纯编码只占热态端到端约 1%~2%，其余主要是 4 步采样与 VAE 解码喵。
2. **量化档位生成质量基本一致**：同尺寸下 int8、w4a8 与 bf16 余弦差异约在 0.0001~0.0034，肉眼生成效果差异极小，w4a8 档位可显著降低显存占用；0.8B LoRA 三档 merged 权重的出图文字表现同样基本同级。
3. **4B w4a8 条件向量仍最接近 9B**：余弦均值与最小值仍高于 0.8B / Gemma，长 JSON 排版的主横幅、副标题及展板文字均完整正确，细节表现接近官方 9B。
4. **专名识别仍是小模型的硬伤**：只给名称时，9B 画对了，4B 和 2B 会认错同作品的其他角色，0.8B bf16 完全认不出，0.8B bf16（LoRA merged）虽落入作品域并带光环但仍不是鬼方カヨコ本体，Gemma3-270M 也画错角色。
5. **中文汉字能力分层明显**：Qwen3.5-0.8B LoRA 在 case04 招牌上能写对「蜜雪冰城」，但 case10 主横幅把「显卡」写成「显片」，复杂长文本仍有偏差；Gemma3-270M LoRA 构图与画风正常，但中文汉字普遍伪字形、长描述还会内容跑偏。
6. **余弦相似度不能完全对应最终画质**：余弦能反映文本特征的偏离程度，但数值高低不能作为图像质量的绝对判定标准；Gemma3-270M 余弦明显更低，构图与画风仍可用，0.8B bf16（LoRA merged）余弦 0.8058 略低于 0.8B bf16 的 0.8149，但 cos 最小值 0.7819 高于后者的 0.7640，量化三档也更稳。

## 复现

出图流程使用 ComfyUI 与 `MossCLIPLoader` 节点，按上述「口径」表配置参数即可复现对应的出图结果与耗时。节点使用方法见 [comfyui-node.md](comfyui-node.md)。

## 附加对照：SD tag 与中文自然语言

### 原始提示词

固定条件：1024×1024、seed 42、4 步、cfg 1.0、euler / sgm_uniform、LoRA `MOSS-Image-SFT-4-steps`。

**A · SD tag 提示词（JSON 布局）**：

```json
{"summary": {"caption": "城市街头，砂狼シロコ正在单腿跳跃飞踢，身旁立着木牌，阳光明媚，写实构图", "meta": {}, "canvas": {"width": 1024, "height": 1024}}, "items": [{"label": "character", "caption": "1girl, shiroko_(blue_archive), jumping, flying_kick, dynamic_pose, looking_at_viewer", "bbox": [-362.0, -412.0, 438.0, 168.0]}, {"label": "text", "caption": "右侧路边立着的木制招牌", "bbox": [-162.0, 208.0, 238.0, 448.0], "text": "阿拜多斯"}], "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
```

**B · 中文自然语言提示词（JSON 布局）**：

```json
{"summary": {"caption": "城市街头，蔚蓝档案的砂狼白子正在单腿跳跃飞踢，身旁立着木牌，阳光明媚，写实构图", "meta": {}, "canvas": {"width": 1024, "height": 1024}}, "items": [{"label": "character", "caption": "一个少女，蔚蓝档案的砂狼白子，单腿跳跃飞踢，动态姿势，看着镜头", "bbox": [-362.0, -412.0, 438.0, 168.0]}, {"label": "text", "caption": "右侧路边立着的木制招牌", "bbox": [-162.0, 208.0, 238.0, 448.0], "text": "阿拜多斯"}], "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
```

### 图片矩阵

| 档位 | SD tag 提示词 | 中文自然语言提示词 |
|---|---|---|
| 0.8B bf16 | ![](images/matrix-tag-vs-cn/08b-bf16-tag.webp) | ![](images/matrix-tag-vs-cn/08b-bf16-cn.webp) |
| 0.8B int8 | ![](images/matrix-tag-vs-cn/08b-int8-tag.webp) | ![](images/matrix-tag-vs-cn/08b-int8-cn.webp) |
| 0.8B w4a8 | ![](images/matrix-tag-vs-cn/08b-w4a8-tag.webp) | ![](images/matrix-tag-vs-cn/08b-w4a8-cn.webp) |
| 0.8B bf16（LoRA merged） | ![](images/matrix-tag-vs-cn/qwen08b-lora-bf16-tag.webp) | ![](images/matrix-tag-vs-cn/qwen08b-lora-bf16-cn.webp) |
| 0.8B int8（LoRA merged） | ![](images/matrix-tag-vs-cn/qwen08b-lora-int8-tag.webp) | ![](images/matrix-tag-vs-cn/qwen08b-lora-int8-cn.webp) |
| 0.8B w4a8（LoRA merged） | ![](images/matrix-tag-vs-cn/qwen08b-lora-w4a8-tag.webp) | ![](images/matrix-tag-vs-cn/qwen08b-lora-w4a8-cn.webp) |
| Gemma3-270M LoRA | ![](images/matrix-tag-vs-cn/gemma3-270m-lora-tag.webp) | ![](images/matrix-tag-vs-cn/gemma3-270m-lora-cn.webp) |
| 2B bf16 | ![](images/matrix-tag-vs-cn/2b-bf16-tag.webp) | ![](images/matrix-tag-vs-cn/2b-bf16-cn.webp) |
| 2B int8 | ![](images/matrix-tag-vs-cn/2b-int8-tag.webp) | ![](images/matrix-tag-vs-cn/2b-int8-cn.webp) |
| 2B w4a8 | ![](images/matrix-tag-vs-cn/2b-w4a8-tag.webp) | ![](images/matrix-tag-vs-cn/2b-w4a8-cn.webp) |
| 4B w4a8 | ![](images/matrix-tag-vs-cn/4b-w4a8-tag.webp) | ![](images/matrix-tag-vs-cn/4b-w4a8-cn.webp) |
| 9B w4a8（基准） | ![](images/matrix-tag-vs-cn/9b-base-tag.webp) | ![](images/matrix-tag-vs-cn/9b-base-cn.webp) |

### 结论

模型对 danbooru tag 比中文自然语言更熟悉，至少在二次元角色这一块是这样；同一份布局、动作与文字约束下，英文 tag 能把角色外形锁住，中文专名往往只能锁住画风。换成 Qwen3.5-0.8B LoRA 与 Gemma3-270M 后同样呈现这个趋势：SD tag 下两者都能画出银发兽耳、光环等角色特征；中文自然语言下 Qwen3.5-0.8B LoRA 画成白发无兽耳少女，Gemma3-270M 则漂成金发双马尾，木牌上的「阿拜多斯」基本可读。

## LFM2-350M LoRA

LFM2-350M 只支持英文，因此单独列出，不并入上面的中文矩阵评分喵。测试使用合并后的 LFM2-350M LoRA 主干与同一套 seed 42、4 步、cfg 1.0、1024×1024 参数；10 条提示词整体翻译为英文，画面要求出现的文字也改为对应英文喵。

矩阵按 case01~case10 排列，五列两行：

![](images/matrix-en/lfm2-350m-lora-en.webp)

### 英文翻译提示词

1. **基础能力**：`An orange tabby cat wearing a straw hat sits on a windowsill, with cherry blossoms in the background, watercolor style, soft lighting`
2. **专名**：`Kayoko Onikata from Blue Archive crouches in an alley feeding a stray cat`
3. **专名 + 外观**：`Kayoko Onikata from Blue Archive, a girl with long black hair, white streaks, and red eyes, wearing a black uniform, crouching in an alley feeding a stray cat, anime illustration style`
4. **世界知识**：`The Snow King from Mixue Ice Cream & Tea stands at the store entrance`
5. **世界知识 + 外观**：`The Snow King from Mixue Ice Cream & Tea, a white snowman mascot with a round body, red scarf, golden crown, and a torch, standing in front of a milk tea shop`
6. **英文短文本**：`A wooden sign with the words "Catgirl Cafe" written in regular script, hanging at the entrance of a cafe, daytime, realistic style`
7. **多格布局 + 指定台词**：`A four-panel manga in a 2x2 layout, featuring an orange-haired catgirl in a maid outfit. Japanese manga style, black-and-white line art, each panel has a border and a white speech bubble with English text:\nPanel 1: She is kneading dough, the bubble says "Today I'll definitely succeed!"\nPanel 2: The oven is smoking, she is surprised, the bubble says "Huh? Why is it smoking?"\nPanel 3: Her face is covered in flour and she looks frustrated, the bubble says "Ugh, not again..."\nPanel 4: She holds out a burnt cake but looks happy, the bubble says "It's burnt, but it still tastes okay!"`
8. **品牌 logo**：`Generate the official DeepSeek logo, pure white background, centered composition, flat vector style, with the black sans-serif text "deepseek" below the symbol`
9. **年代质感**：`A candid photo from the year 2000: an old town street at dusk, a group of young people in wide-leg jeans and loose short-sleeve T-shirts posing together in front of a small convenience store, with brick walls, old bicycles, and utility poles in the background, 4:3 landscape composition, Kodak film look, slight grain and a yellow-green color cast, direct flash, amateur snapshot composition`
10. **长结构化 JSON**：内容与中文第 10 条 bbox 布局一致，`summary` 与各 `items` 的 `caption`/`text` 译为英文，例如主横幅 `Donate 1L of sperm, get a 5090 graphics card`、右侧竖排 `Sperm donation is the bond of life`；`width/height/bbox_coord_space/bbox_format` 及全部 bbox 数值不变喵。

### 结果观察

- **英文下构图与画风可用**：case01 水彩草帽橘猫、case03 黑长发白挑染红瞳少女喂猫、case05 雪人金冠红围巾火炬红披风都能对上喵；case09 2000 年夜景合影也有胶片偏色与颗粒感喵。
- **画面中文字仍是伪英文/错拼**：case07 四格漫画有完整 2×2 与可读气泡，但写成「Today I'll defiedly success!」「Huh? Wer is it smoking?」「Ugh, not anoor...」「It's burnd, but stelt taats ahook!」喵；case08 只画出纯文字且拼成「deepsek」；case10 长 JSON 的帐篷、横幅、展板、女性、两名男生和桌面仪器齐全，但横幅写成「DONATE 1L OF SPIRM GET A 5090 GRAPHIS OF LIFE」、展板写成「Sperm Donation Knowledy」喵。
- **只给名称仍会跑偏**：case02「Kayoko Onikata from Blue Archive」画成霓虹字加猫；case04「The Snow King from Mixue Ice Cream & Tea」店招写成「MIXOUE」且雪王变成姜饼/雪人混合形象喵。
- **结论**：LFM2-350M 在英文下能稳定构图和跟随部分属性，但专名绑定、英文拼写和长文本准确性都还不可靠；由于只支持英文，不能拿它的中文表现与 Qwen / Gemma 中文结果直接比较喵。
