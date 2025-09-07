from builtins import range
import numpy as np

# import numexpr as ne # ~~DELETE LINE~~


def affine_forward(x, w, b):
    """
    Computes the forward pass for an affine (fully-connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    x_reshaped = x.reshape(x.shape[0], -1)
    out = x_reshaped.dot(w) + b
    ###########################################################################
    # TODO: Implement the affine forward pass. Store the result in out. You   #
    # will need to reshape the input into rows.                               #
    ###########################################################################

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """
    Computes the backward pass for an affine layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the affine backward pass.                               #
    ###########################################################################
    x_reshaped = x.reshape(x.shape[0], -1) # (N, D)
    
    # 根据链式法则计算梯度
    # L 对 b 的梯度 db
    # 本地梯度 ∂(XW+b)/∂b = 1，所以 db = dout * 1，并对 batch 求和
    db = np.sum(dout, axis=0) # (M,)
    
    # L 对 w 的梯度 dw
    # 本地梯度 ∂(XW+b)/∂W = X^T
    dw = x_reshaped.T.dot(dout) # (D, M)
    
    # L 对 x 的梯度 dx
    # 本地梯度 ∂(XW+b)/∂X = W^T
    dx_reshaped = dout.dot(w.T) # (N, D)
    
    # 将 dx reshape 回 x 的原始形状
    dx = dx_reshaped.reshape(x.shape)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """
    Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = None
    ###########################################################################
    # TODO: Implement the ReLU forward pass.                                  #
    ###########################################################################
    out = np.maximum(0, x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """
    Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Implement the ReLU backward pass.                                 #
    ###########################################################################
    # ReLU的本地梯度在 x > 0 的位置是 1，在 x <= 0 的位置是 0。
    # 因此，下游梯度 dx 是上游梯度 dout 在 x > 0 位置的“掩码（mask）”版本。
    # 只有在前向传播时 x > 0 的位置，梯度才能向后传播。
    dx = dout * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


import numpy as np

def batchnorm_forward(x, gamma, beta, bn_param):
    """
    批归一化的前向传播。

    在训练期间，样本均值和（未修正的）样本方差由小批量统计数据计算得出，
    并用于归一化输入数据。同时，我们还保留每个特征的均值和方差的指数衰减
    运行平均值，这些平均值用于在测试时归一化数据。

    每个时间步，我们使用动量参数更新运行均值和方差：

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    输入:
    - x: 数据，形状为 (N, D)
    - gamma: 缩放参数，形状为 (D,)
    - beta: 平移参数，形状为 (D,)
    - bn_param: 包含以下键的字典：
      - mode: 'train' 或 'test'；必需
      - eps: 用于数值稳定性的常量
      - momentum: 用于运行均值/方差的常量
      - running_mean: 形状为 (D,) 的数组，给出特征的运行均值
      - running_var: 形状为 (D,) 的数组，给出特征的运行方差

    返回一个元组:
    - out: 形状为 (N, D) 的输出
    - cache: 反向传播中需要的值的元组
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: 实现批归一化的训练时前向传播。                                  #
        # 使用小批量统计数据计算均值和方差，用这些统计数据归一化输入数据，        #
        # 然后使用 gamma 和 beta 缩放和平移归一化后的数据。                     #
        #                                                                     #
        # 你应该将输出存储在 out 变量中。反向传播需要的任何中间变量都应存储在   #
        # cache 变量中。                                                      #
        #                                                                     #
        # 你还应该使用计算出的样本均值和方差以及动量变量来更新运行均值和运行方差，#
        # 将结果存储在 running_mean 和 running_var 变量中。                   #
        #######################################################################
        
        # 1. 计算小批量数据的均值和方差
        sample_mean = np.mean(x, axis=0)
        sample_var = np.var(x, axis=0)
        
        # 2. 归一化数据
        x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps)
        
        # 3. 缩放和平移
        out = gamma * x_normalized + beta
        
        # 4. 更新运行均值和运行方差，用于测试时
        running_mean = momentum * running_mean + (1 - momentum) * sample_mean
        running_var = momentum * running_var + (1 - momentum) * sample_var
        
        # 5. 存储反向传播需要的中间变量
        cache = (x, sample_mean, sample_var, eps, gamma, x_normalized)
        

        #######################################################################
        #                           代码结束                                  #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: 实现批归一化的测试时前向传播。                                  #
        # 使用运行均值和方差来归一化输入数据，然后使用 gamma 和 beta 缩放和平移。#
        # 将结果存储在 out 变量中。                                           #
        #######################################################################
        # --- 代码开始 ---
        
        # 在测试模式下，使用训练时累积的运行均值和方差
        x_normalized = (x - running_mean) / np.sqrt(running_var + eps)
        out = gamma * x_normalized + beta
        cache = None # 测试时不需要缓存
        
        #######################################################################
        #                           代码结束                                  #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # 将更新后的运行均值和方差存回 bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """
    Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    # Referencing the original paper (https://arxiv.org/abs/1502.03167)       #
    # might prove to be helpful.                                              #
    ###########################################################################
    # 从缓存中解包中间变量
    x, sample_mean, sample_var, eps, gamma, x_normalized = cache
    N = x.shape[0]

    # 1. 计算 dbeta: 对 beta 的梯度是上游梯度的总和
    dbeta = np.sum(dout, axis=0)

    # 2. 计算 dgamma: 对 gamma 的梯度是上游梯度与归一化 x 的乘积之和
    dgamma = np.sum(dout * x_normalized, axis=0)

    # 3. 计算 dx: 对输入 x 的梯度（这是最复杂的部分）
    # 首先，计算对归一化 x 的梯度
    dx_normalized = dout * gamma
    
    # 计算标准差的倒数
    std_inv = 1.0 / np.sqrt(sample_var + eps)
    
    # 根据简化公式计算 dx
    dx = (1.0 / N) * std_inv * (
        N * dx_normalized
        - np.sum(dx_normalized, axis=0)
        - x_normalized * np.sum(dx_normalized * x_normalized, axis=0)
    )
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """
    Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ###########################################################################
    # 从缓存中解包中间变量
    x, sample_mean, sample_var, eps, gamma, x_normalized = cache
    N = x.shape[0]

    # 1. 计算 dbeta
    dbeta = np.sum(dout, axis=0)

    # 2. 计算 dgamma
    dgamma = np.sum(dout * x_normalized, axis=0)

    # 3. 计算 dx (使用与上面相同的简化公式)
    dx_normalized = dout * gamma
    std_inv = 1.0 / np.sqrt(sample_var + eps)
    dx = (1.0 / N) * std_inv * (
        N * dx_normalized
        - np.sum(dx_normalized, axis=0)
        - x_normalized * np.sum(dx_normalized * x_normalized, axis=0)
    )
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def layernorm_forward(x, gamma, beta, ln_param):
    """
    Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # 步骤1: 沿特征维度(axis=1)计算每个样本的均值
    # keepdims=True 确保结果的形状为 (N, 1) 以便广播
    mean = np.mean(x, axis=1, keepdims=True)
    
    # 步骤2: 沿特征维度(axis=1)计算每个样本的方差
    var = np.var(x, axis=1, keepdims=True)
    
    # 步骤3: 对每个样本进行归一化
    # std 的形状为 (N, 1)
    std = np.sqrt(var + eps)
    x_hat = (x - mean) / std
    
    # 步骤4: 使用 gamma 和 beta 进行缩放和平移
    out = gamma * x_hat + beta
    
    # 缓存反向传播所需的中间变量
    cache = (x, gamma, x_hat, mean, var, eps, std)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """
    Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    # 从缓存中解包中间变量
    x, gamma, x_hat, mean, var, eps, std = cache
    N, D = dout.shape
    
    # 步骤1: 计算 dbeta 和 dgamma (这与BN完全相同)
    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)
    
    # 步骤2: 反向传播到归一化后的数据 x_hat
    dx_hat = dout * gamma
    
    # 步骤3: 反向传播到 dx (这是BN反向传播的 'axis=1' 版本)
    # 准备 x_centered, 形状为 (N, D)
    x_centered = x - mean
    
    # 反向传播到方差 dvar, 形状为 (N, 1)
    dvar = np.sum(dx_hat * x_centered, axis=1, keepdims=True) * -0.5 * (std**-3)
    
    # 反向传播到均值 dmean, 形状为 (N, 1)
    dmean = np.sum(dx_hat * (-1/std), axis=1, keepdims=True) + dvar * np.sum(-2 * x_centered, axis=1, keepdims=True) / D
    
    # 最终反向传播到输入 x
    # 梯度通过三条路径汇合到x: 直接路径(dx_hat/std), 通过方差的路径, 通过均值的路径
    dx = (dx_hat / std) + (dvar * 2 * x_centered / D) + (dmean / D)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """
    执行（反向）Dropout的前向传播。

    输入:
    - x: 输入数据，任何形状
    - dropout_param: 包含以下键的字典：
      - p: Dropout参数。我们以概率p保留每个神经元的输出。
      - mode: 'test' 或 'train'。如果是训练模式，则执行dropout；
        如果是测试模式，则直接返回输入。
      - seed: 随机数生成器的种子。传递种子使此函数具有确定性，
        这在梯度检查时需要，但在实际网络中不需要。

    输出:
    - out: 与x形状相同的数组。
    - cache: 元组(dropout_param, mask)。在训练模式下，mask是用于
      与输入相乘的dropout掩码；在测试模式下，mask为None。
    
    注意: 请实现 **反向Dropout (inverted dropout)**, 而不是普通版本的Dropout。
    """
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: 实现反向Dropout的训练阶段前向传播。                             #
        # 将dropout掩码存储在mask变量中。                                       #
        #######################################################################
        # 1. 创建一个与输入x形状相同的掩码(mask)。
        #    掩码中的值应以概率p为1，概率1-p为0。
        #    (np.random.rand(*x.shape) < p) 会生成一个布尔数组，满足此条件。
        mask = (np.random.rand(*x.shape) < p) / p
        
        # 2. 将掩码应用到输入x上。
        out = x * mask
        
        # 3. 反向Dropout的关键：在训练时，将输出除以p。
        #    这样做的好处是，在测试时我们不需要做任何缩放，可以直接使用输出。
        #    上面一步将mask直接定义为 (布尔值 / p)，已经包含了缩放操作。
        #######################################################################
        #                           代码结束                                  #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: 实现反向Dropout的测试阶段前向传播。                             #
        #######################################################################
        # 在测试阶段，我们不进行任何操作，直接返回输入。
        # 因为在训练时已经通过除以p进行了缩放，所以测试时神经元的期望输出
        # 与训练时相同，无需额外处理。
        out = x
        #######################################################################
        #                           代码结束                                  #
        #######################################################################

    cache = (dropout_param, mask)
    # 确保输出的数据类型与输入相同
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """
    执行（反向）Dropout的反向传播。

    输入:
    - dout: 上游导数，任何形状
    - cache: 来自dropout_forward的(dropout_param, mask)。
    """
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: 实现反向Dropout的训练阶段反向传播                               #
        #######################################################################
        # 在反向传播时，我们只需要将上游梯度dout再次应用相同的掩码即可。
        # 因为在前向传播时被“杀死”的神经元（mask=0），其梯度也应该为0。
        dx = dout * mask
        #######################################################################
        #                           代码结束                                  #
        #######################################################################
    elif mode == "test":
        # 在测试模式下，dropout层就像一个恒等函数，所以梯度直接通过。
        dx = dout
    return dx


def conv_forward_naive(x, w, b, conv_param):
    """
    A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.


    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    # 1. 从输入和参数中提取维度信息
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride = conv_param['stride']
    pad = conv_param['pad']

    # 2. 计算输出特征图的尺寸
    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    # 3. 初始化输出张量
    out = np.zeros((N, F, H_out, W_out))

    # 4. 对输入数据进行零填充
    # np.pad的第二个参数指定每个维度的填充宽度
    # ((0,0), (0,0), (pad,pad), (pad,pad)) 分别对应 N, C, H, W 四个维度
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant', constant_values=0)

    # 5. 实现卷积操作 (四层嵌套循环)
    for n in range(N):  # 遍历每一张图片
        for f in range(F):  # 遍历每一个滤波器
            for i in range(H_out):  # 遍历输出的高度
                for j in range(W_out):  # 遍历输出的宽度
                    # 计算当前感受野(receptive field)在填充后输入中的位置
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW
                    
                    # 从填充后的输入中切片出当前窗口
                    window = x_padded[n, :, h_start:h_end, w_start:w_end]
                    
                    # 执行卷积：将窗口与滤波器进行元素级乘法，然后求和，最后加上偏置
                    conv_sum = np.sum(window * w[f]) + b[f]
                    
                    # 将结果存入输出张量
                    out[n, f, i, j] = conv_sum
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    # 1. 从缓存中解包变量并提取维度信息
    x, w, b, conv_param = cache
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride = conv_param['stride']
    pad = conv_param['pad']
    _, _, H_out, W_out = dout.shape

    # 2. 初始化梯度张量
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros_like(b)

    # 3. 对输入数据进行与前向传播时相同的填充
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant', constant_values=0)
    # 同样创建一个用于累加dx梯度的填充版本
    dx_padded = np.zeros_like(x_padded)

    # 4. 实现反向传播 (四层嵌套循环)
    for n in range(N):  # 遍历每一张图片
        for f in range(F):  # 遍历每一个滤波器
            for i in range(H_out):  # 遍历输出的高度
                for j in range(W_out):  # 遍历输出的宽度
                    # 获取当前位置的上游梯度
                    dout_val = dout[n, f, i, j]

                    # (1) 计算偏置的梯度 db
                    # 偏置b[f]影响了整个第f个输出特征图，所以将该图的所有上游梯度累加起来
                    db[f] += dout_val
                    
                    # 定位到当前计算所使用的输入窗口
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW
                    window = x_padded[n, :, h_start:h_end, w_start:w_end]
                    
                    # (2) 计算权重的梯度 dw
                    # dw的梯度等于输入窗口与上游梯度的乘积，然后累加
                    dw[f] += window * dout_val
                    
                    # (3) 计算输入的梯度 dx
                    # 将滤波器权重乘以dout，累加到dx_padded的相应位置
                    dx_padded[n, :, h_start:h_end, w_start:w_end] += w[f] * dout_val

    # 5. 裁剪掉dx_padded的填充部分，得到最终的dx
    # 如果pad为0，则 dx_padded[:, :, 0:-0, 0:-0] 会出错，所以需要判断
    if pad > 0:
      dx = dx_padded[:, :, pad:-pad, pad:-pad]
    else:
      dx = dx_padded
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """
    A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    # 1. 从输入和参数中提取维度信息
    N, C, H, W = x.shape
    pool_height = pool_param['pool_height']
    pool_width = pool_param['pool_width']
    stride = pool_param['stride']
    
    # 2. 计算输出数据的尺寸
    H_out = 1 + (H - pool_height) // stride
    W_out = 1 + (W - pool_width) // stride

    # 3. 初始化输出张量
    out = np.zeros((N, C, H_out, W_out))

    # 4. 实现最大池化操作 (四层嵌套循环)
    for n in range(N):          # 遍历每一张图片
        for c in range(C):      # 遍历每一个通道
            for i in range(H_out):      # 遍历输出的高度
                for j in range(W_out):  # 遍历输出的宽度
                    # 计算当前池化窗口在输入中的位置
                    h_start = i * stride
                    h_end = h_start + pool_height
                    w_start = j * stride
                    w_end = w_start + pool_width
                    
                    # 从输入中切片出当前窗口
                    window = x[n, c, h_start:h_end, w_start:w_end]
                    
                    # 在窗口内找到最大值，并存入输出张量
                    out[n, c, i, j] = np.max(window)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    # 1. 从缓存中解包变量并提取维度信息
    x, pool_param = cache
    N, C, H, W = x.shape
    pool_height = pool_param['pool_height']
    pool_width = pool_param['pool_width']
    stride = pool_param['stride']
    _, _, H_out, W_out = dout.shape
    
    # 2. 初始化输入的梯度张量
    dx = np.zeros_like(x)

    # 3. 实现反向传播 (四层嵌套循环)
    # 核心思想：梯度只会流向前向传播时每个窗口中的最大值所在的位置。
    for n in range(N):          # 遍历每一张图片
        for c in range(C):      # 遍历每一个通道
            for i in range(H_out):      # 遍历输出的高度
                for j in range(W_out):  # 遍历输出的宽度
                    # 定位到前向传播时所使用的输入窗口
                    h_start = i * stride
                    h_end = h_start + pool_height
                    w_start = j * stride
                    w_end = w_start + pool_width
                    window = x[n, c, h_start:h_end, w_start:w_end]
                    
                    # 在窗口中找到最大值
                    max_val = np.max(window)
                    
                    # 获取上游梯度
                    grad = dout[n, c, i, j]
                    
                    # 将梯度只传递给窗口中等于最大值的元素
                    # (注意：如果窗口中有多个相同的最大值，梯度会平分给它们，
                    #  但简单的实现是都加上梯度，这里我们用一个布尔掩码来实现)
                    mask = (window == max_val)
                    dx[n, c, h_start:h_end, w_start:w_end] += grad * mask
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """
    Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # 1. 获取输入数据的维度
    N, C, H, W = x.shape
    
    # 2. 将4D张量 (N, C, H, W) 变形为2D矩阵 (N*H*W, C)
    #    首先将通道维度(C)移动到最后，变为 (N, H, W, C)，
    #    然后reshape，这样每个通道的 N*H*W 个像素就构成了“批次”
    x_reshaped = x.transpose(0, 2, 3, 1).reshape(N * H * W, C)
    
    # 3. 调用已经实现的普通批量归一化函数
    out_reshaped, cache = batchnorm_forward(x_reshaped, gamma, beta, bn_param)
    
    # 4. 将输出从2D矩阵 (N*H*W, C) 恢复为4D张量 (N, C, H, W)
    out = out_reshaped.reshape(N, H, W, C).transpose(0, 3, 1, 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # 1. 获取上游梯度的维度
    N, C, H, W = dout.shape
    
    # 2. 将4D的上游梯度 dout 变形为2D矩阵，以匹配普通BN反向传播的输入要求
    dout_reshaped = dout.transpose(0, 2, 3, 1).reshape(N * H * W, C)
    
    # 3. 调用已经实现的普通批量归一化反向传播函数
    dx_reshaped, dgamma, dbeta = batchnorm_backward(dout_reshaped, cache)
    
    # 4. 将输出的梯度 dx 从2D矩阵恢复为4D张量
    dx = dx_reshaped.reshape(N, H, W, C).transpose(0, 3, 1, 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """
    Computes the forward pass for spatial group normalization.
    In contrast to layer normalization, group normalization splits each entry
    in the data into G contiguous pieces, which it then normalizes independently.
    Per feature shifting and scaling are then applied to the data, in a manner identical to that of batch normalization and layer normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    # 1. 获取输入维度
    N, C, H, W = x.shape
    
    # 2. 将输入x变形，以隔离出G个组
    # (N, C, H, W) -> (N, G, C//G, H, W)
    # 然后将每个组内的所有特征 (C//G, H, W) 看作一个整体进行归一化
    # 最终变形为 (N*G, C//G * H * W)，使其看起来像一个标准的2D归一化问题
    x_reshaped = x.reshape(N * G, C // G * H * W)
    
    # 3. 对每个组（现在是 x_reshaped 的每一行）独立地进行层归一化
    # 沿特征维度 (axis=1) 计算均值和方差
    mean = np.mean(x_reshaped, axis=1, keepdims=True)
    var = np.var(x_reshaped, axis=1, keepdims=True)
    std = np.sqrt(var + eps)
    
    # 归一化
    x_hat_reshaped = (x_reshaped - mean) / std
    
    # 4. 将归一化后的数据恢复到原始形状
    x_hat = x_hat_reshaped.reshape(N, C, H, W)
    
    # 5. 应用缩放 (gamma) 和位移 (beta)
    # gamma 和 beta 的形状 (1, C, 1, 1) 可以通过广播正确地应用
    out = x_hat * gamma + beta
    
    # 6. 缓存反向传播所需的中间变量
    cache = (x, gamma, x_hat, G, std, x_reshaped)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    # 1. 从缓存中解包变量
    x, gamma, x_hat, G, std, x_reshaped = cache
    N, C, H, W = x.shape
    
    # 2. 计算 dgamma 和 dbeta
    # 这是最简单的部分，对 dout 进行求和即可
    # keepdims=True 保持维度为 (1, C, 1, 1)
    dgamma = np.sum(dout * x_hat, axis=(0, 2, 3), keepdims=True)
    dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)
    
    # 3. 反向传播到归一化之前的数据 dx_hat
    dx_hat = dout * gamma
    
    # 4. 将 dx_hat 变形为与前向传播时相同的2D形状
    dx_hat_reshaped = dx_hat.reshape(N * G, C // G * H * W)
    
    # 5. 计算 dx 的梯度，这部分逻辑与 layernorm_backward 完全相同
    # (a) 准备 x_hat_reshaped
    x_hat_reshaped = x_reshaped / std
    
    # (b) 计算 dx 的反向传播（基于 layernorm_backward 的推导）
    D_group = C // G * H * W # 每个组内的特征数量
    dx_reshaped = (1. / D_group / std) * (D_group * dx_hat_reshaped - \
                  np.sum(dx_hat_reshaped, axis=1, keepdims=True) - \
                  x_hat_reshaped * np.sum(dx_hat_reshaped * x_hat_reshaped, axis=1, keepdims=True))

    # 6. 将 dx 的梯度恢复到原始输入的4D形状
    dx = dx_reshaped.reshape(N, C, H, W)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


import numpy as np

def svm_loss(x, y):
    """
    Computes the loss and gradient for multiclass SVM classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None
    ###########################################################################
    # TODO: Copy over your solution from A1.
    ###########################################################################
    # START OF YOUR CODE
    
    num_train = x.shape[0]
    
    # -- Loss Calculation --
    
    # 1. Using advanced indexing, get the scores of the correct classes for all N samples.
    #    Reshape it to (N, 1) so it can be broadcast correctly.
    correct_class_scores = x[np.arange(num_train), y].reshape(num_train, 1)

    # 2. Calculate the margin for all classes against the correct class.
    #    The formula is s_j - s_yi + delta. We use a standard delta of 1.
    margins = x - correct_class_scores + 1

    # 3. The loss formula sums over j != y_i. An easy way to handle this is to
    #    set the margin for the correct class to 0, ensuring it won't contribute to the loss.
    margins[np.arange(num_train), y] = 0

    # 4. Apply the hinge loss function: L = max(0, margin).
    hinge_loss = np.maximum(0, margins)

    # 5. Compute the total data loss by summing all hinge losses and averaging.
    loss = np.sum(hinge_loss) / num_train

    # -- Gradient Calculation --
    
    # 1. Create a binary mask. For each element, the mask is 1 if the margin was
    #    violated (hinge_loss > 0), and 0 otherwise. This represents the gradient
    #    contribution for all incorrect classes.
    binary_mask = (hinge_loss > 0).astype(int)

    # 2. For each sample (row), count how many incorrect classes violated the margin.
    #    This sum determines the gradient for the correct class's score.
    num_violations = np.sum(binary_mask, axis=1)

    # 3. The gradient for the correct class's score is the negative of the number of
    #    violations for that sample.
    binary_mask[np.arange(num_train), y] = -num_violations

    # 4. The final gradient dx is the mask averaged over the number of samples.
    dx = binary_mask / num_train

    # END OF YOUR CODE
    ###########################################################################
    return loss, dx


import numpy as np

def softmax_loss(x, y):
    """
    Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from A1.
    ###########################################################################
    # START OF YOUR CODE
    
    num_train = x.shape[0]

    # 1. 数值稳定性处理：
    #    为了防止在计算指数时发生数值溢出，我们将每一行的得分都减去该行的最大值。
    #    这个操作不会改变最终的概率分布。
    shifted_scores = x - np.max(x, axis=1, keepdims=True)

    # 2. 计算概率矩阵：
    #    首先对稳定化后的得分取指数，然后按行归一化，得到每个样本在各个类别上的概率。
    exp_scores = np.exp(shifted_scores)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # 形状: (N, C)

    # 3. 计算损失函数：
    #    损失是所有样本的正确类别对应的“负对数概率”的平均值。
    #    我们使用NumPy的高级索引来一次性提取出所有正确类别的概率。
    correct_log_probs = -np.log(probs[np.arange(num_train), y])
    
    #    将所有样本的损失相加，然后除以样本总数得到平均损失。
    loss = np.sum(correct_log_probs) / num_train

    # 4. 计算梯度：
    #    损失对得分x的梯度有一个简洁的形式：P - Y_one_hot，
    #    其中P是概率矩阵，Y_one_hot是真实标签的one-hot编码矩阵。
    dx = probs.copy()
    
    #    我们通过在每个样本的正确类别概率上减1来高效地实现 P - Y_one_hot。
    dx[np.arange(num_train), y] -= 1
    
    #    最后，将梯度除以样本总数得到平均梯度。
    dx /= num_train
    
    # END OF YOUR CODE
    ###########################################################################
    return loss, dx
