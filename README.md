# CS231n: Convolutional Neural Networks for Visual Recognition - Assignments

## 项目简介

本项目是斯坦福大学课程 [CS231n: Convolutional Neural Networks for Visual Recognition](http://cs231n.stanford.edu/) 的作业实现。CS231n 是深度学习和计算机视觉领域的经典入门课程，内容涵盖了从基础的图像分类到目标检测、图像生成等多个前沿主题。

该仓库记录了我在学习本课程时的代码实现、笔记和实验结果。

- **官方课程链接:** [https://cs231n.stanford.edu/](https://cs231n.stanford.edu/)
- **作业说明链接:** [https://cs231n.stanford.edu/assignments.html](https://cs231n.stanford.edu/assignments.html)
- **参考实现:** [https://github.com/mantasu/cs231n](https://github.com/mantasu/cs231n)

## 实验环境

本项目的所有实验均在 **Google Colaboratory (Colab)** 平台上完成。

使用 Colab 的优势在于：
- **免费的 GPU 加速**: 可以免费使用 Tesla K80, T4 等 GPU，极大地加速了模型的训练过程。
- **环境预配置**: Colab 已经预装了 PyTorch, TensorFlow, NumPy, Matplotlib 等绝大多数必需的 Python 库，无需在本地进行繁琐的环境配置。
- **云端存储**: 作业代码和数据集可以方便地与 Google Drive 同步，便于管理和访问。

## 作业内容

本仓库包含了以下三个主要作业的实现：

### Assignment 1: 图像分类基础

这个作业主要关注图像分类的基础算法，从零开始实现核心模块。

- **Q1: k-Nearest Neighbor (kNN) 分类器**: 实现并理解 kNN 分类器，这是最基础的实例学习算法。
- **Q2: 线性分类器 (SVM & Softmax)**: 实现并训练支持向量机 (SVM) 和 Softmax 线性分类器。
- **Q3: 全连接神经网络 (Two-Layer Fully-Connected Network)**: 实现一个简单的两层全连接神经网络。
- **Q4: 特征工程**: 探索在 CIFAR-10 数据集上使用颜色直方图、梯度方向直方图 (HOG) 等手动提取的特征。

### Assignment 2: 神经网络核心模块

这个作业深入到神经网络的内部，手动实现优化算法、正则化以及主流的层结构。

- **Q1: 全连接层 (Fully-connected Layers)**: 从零实现全连接网络的前向和反向传播。
- **Q2: 批量归一化 (Batch Normalization)**: 实现并理解批量归一化层，它能有效加速模型收敛。
- **Q3: Dropout**: 实现 Dropout 层，一种强大的正则化技术，用于防止模型过拟合。
- **Q4: 卷积神经网络 (Convolutional Networks)**: 实现卷积层和池化层，构建一个真正的卷积神经网络。
- **Q5: PyTorch / TensorFlow**: 使用主流深度学习框架（如 PyTorch）来构建和训练一个更复杂的 CNN 模型。

### Assignment 3: 高级主题

这个作业探索了计算机视觉中的一些高级和前沿主题。

- **Q1: 图像描述 (Image Captioning)**: 结合 RNN 和 CNN，构建一个模型，使其能够为输入的图片生成描述性文字。
- **Q2: 生成对抗网络 (Generative Adversarial Networks - GANs)**: 实现一个 GAN，用于生成手写数字（MNIST 数据集）。
- **Q3: 风格迁移 (Style Transfer)**: 利用预训练的 CNN 模型提取内容和风格特征，将一张图片的内容和另一张图片的艺术风格融合在一起。

## 如何运行

1.  将本仓库克隆或下载到本地。
2.  将对应的作业文件夹上传到你的 Google Drive。
3.  在 Google Colab 中打开相应的 `.ipynb` 笔记本文件。
4.  根据笔记本中的指示，挂载你的 Google Drive (`from google.colab import drive; drive.mount('/content/drive')`)。
5.  修改代码中的文件路径以匹配你在 Google Drive 中的存放位置。
6.  按照笔记本的单元格顺序依次执行代码，完成实验。

祝学习愉快！
