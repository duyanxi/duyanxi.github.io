---
layout: post
title: "The Bitter Lesson of Heuristic Learning"
date: 2026-12-30 15:00:00 +0800
tags:
  - 3D Vision
  - Embodied AI
  - Thoughts
summary: 从 17 轮纯代码演化双目立体匹配到拆解 365 字节灵巧手转笔“天书”，重新思考 Heuristic Learning 的真正意义与边界。
---

<figure>
  <img src="/assets/blog/heuristic-learning/cover.svg" alt="Heuristic Learning: 用代码演化视觉算法，逼近智能的边界">
</figure>

今天最热门的话题莫过于 Jiayi Weng 的 *Beating Neural Nets with Code*（2026 年 12 月）。Astra 只用 code，实现了 ImageNet Top-1 66.0%，超过了 AlexNet 的 56.5%。

在更多的任务上，Heuristic Learning 还能走多远？为此，我尝试让 agent 用 code 解决 Stereo Matching，最终在 Middlebury 2014 与 ETH3D 两个真实双目数据集上自主演化了 17 轮，最终达到了一些 2025 年相关工作的水平。

<figure>
  <img src="/assets/blog/heuristic-learning/evolution_curve.png" alt="纯代码双目立体匹配 17 轮自主演化轨迹">
  <figcaption>图 1：零神经网络双目立体匹配在 Middlebury 2014 与 ETH3D 上的 17 轮自主迭代曲线——开发集综合误差下降 62.0%（12.55% → 4.77%），未见测试集误差腰斩 50.9%（22.98% → 11.29%）。</figcaption>
</figure>

<figure>
  <img src="/assets/blog/heuristic-learning/pareto_curve.webp" alt="17 轮演化在 Dev 与未见 Val 上的精度-耗时帕累托前沿曲线">
  <figcaption>图 2：17 轮自主演化在 Dev 与未见 Val 上的精度-耗时帕累托前沿推进（从 OpenCV SGBM 一路推进至双专家融合的 hl_v16b）。</figcaption>
</figure>

<figure>
  <img src="/assets/blog/heuristic-learning/qualitative_comparison.webp" alt="真实双目场景 5 列对比：SGBM vs 零神经网络 hl_v16b vs GT 与误差图">
  <figcaption>图 3：3 个真实双目场景的 5 列实测对比（左图 / SGBM HH / Ours hl_v16b / GT / 误差叠加）——前两行 Middlebury Adirondack 与 ETH3D delivery_area_2l 误差分别下降 7.6× 与 8.6×；第 3 行未见场景 Vintage 虽大幅优于 SGBM，但在反光电视屏与纯白表面清晰撞上了“语义可观测性墙”。</figcaption>
</figure>

<figure>
  <img src="/assets/blog/heuristic-learning/gt_ours_error.webp" alt="Middlebury 真实场景 GT、hl_v16b 预测视差与连续误差图对比">
  <figcaption>图 4：Middlebury 2014 真实场景（Adirondack、Motorcycle 与未见测试场景 Vintage）的 GT 视差、hl_v16b 预测结果与连续像素误差图（|Pred − GT|）。</figcaption>
</figure>

<figure>
  <img src="/assets/blog/heuristic-learning/sota_positioning.png" alt="Middlebury 2014 与 ETH3D 四梯队 SOTA 严格同口径全景定位">
  <figcaption>图 5：Middlebury 2014（15H 官方加权 bad 2.0）与 ETH3D（bad 1.0）四梯队 SOTA 对比：纯代码演化出的算法超越了经典顶会方法与部分 2025 年无监督/零样本深度学习方法，但在白墙、镜面等无纹理区域与视觉基础模型之间仍隔着一道“语义可观测性墙”。</figcaption>
</figure>

不过我越做越感觉疑惑，这个问题本来就不需要 NN 解决，NN 只是进一步把这个问题从 80 分推到了 90 分。那 Heuristic Learning 的范式和我让 agent 改任何一个代码有什么区别呢？

仔细想想，很多在博客里大放异彩的任务，游戏、控制、围棋、甚至传统图像特征，在神经网络出现之前本来就能靠数学和算法解决。这也是我一直认为的，很多问题在 neural network 出现之前都能通过数学的方法解决，NN 出现之后只是进一步提高了解决的效果。但是有一些问题在 NN 出现之后也没很好的解决，比如我们没办法通过几行代码写出一个 ChatGPT，这是信息论的不可压缩性已经证明的。理论上，“找到任意数据的绝对最短程序”这件事本身，也早已被图灵停机问题证明不可计算。

Heuristic Learning 最大的意义是让我们重新思考解决问题的方式。最近我们遇到一些问题，都陷入了收集一批数据，标一批数据，然后训练一个模型来解决的思维定势。但是很多问题，特别是视觉和机器人中的问题，在没有深度学习出现之前都已经经过了几十年的发展，不少方法都通过数学方法实现了，且这些方法已经在真正的生产生活中服役了很多年，基于人类编写的 `code-as-policy` 的机器人已经在工厂里干了几十年了。

再回到我最熟悉的 3D 视觉和机器人领域，这个方法有点像 NeRF 到 3DGS 的演化，本质上就是把一个原本几何/光学规律高度明确的问题，从全靠 MLP 拟合，拉回到了显式经典图形学表示 + 高效数值优化，结果既更快又更清晰。在有确定性答案的问题中，在代码空间里逼近 K-复杂度已经不是新闻了。

在让 agent 为我翻译了一下那段灵巧手转笔代码里的天书之后，我还是感觉 Heuristic Learning 没有带来想象中的震撼，一个更强的程序员写出更强的控制代码本来就是必然。如果你认为 agent 的编程技术超过人类，那它优化掉人类之前手写的代码就是一个必然的过程。我还是更期待一个模型能 solve 掉所有问题的 AGI。

<figure>
  <img src="/assets/blog/heuristic-learning/pen_code_decoded.svg" alt="把 365 字节转笔天书翻译成人话左右对照图">
  <figcaption>图 6：把 365 字节灵巧手转笔“天书”翻译成人话：拆开 Code Golf 外壳后，本质是离线搜索出的 8×22 量化关节角度表（176 字符）加上初始相位对齐的 48 步开环循环。</figcaption>
</figure>
