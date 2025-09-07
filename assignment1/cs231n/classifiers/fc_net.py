from builtins import range
from builtins import object
import os
import numpy as np

from ..layers import *
from ..layer_utils import *


import numpy as np


class TwoLayerNet(object):
    """
    一个具有ReLU非线性激活函数和Softmax损失函数的两层全连接神经网络，
    采用模块化的层设计。我们假设输入维度为D，隐藏层维度为H，并在C个类别上进行分类。

    网络架构应该是：affine - relu - affine - softmax。

    注意，这个类本身不实现梯度下降；它将与一个单独的Solver对象交互，
    该对象负责运行优化过程。

    模型的可学习参数存储在 self.params 字典中，
    该字典将参数名称映射到numpy数组。
    """

    def __init__(
        self,
        input_dim=3 * 32 * 32,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
    ):
        """
        初始化一个新的网络。

        输入:
        - input_dim: 整数，给出输入的大小
        - hidden_dim: 整数，给出隐藏层的大小
        - num_classes: 整数，给出要分类的类别数量
        - weight_scale: 标量，给出权重随机初始化时的高斯分布标准差
        - reg: 标量，给出L2正则化强度
        """
        self.params = {}
        self.reg = reg

        ############################################################################
        # TODO: 初始化两层网络的权重和偏置。                                       #
        # 权重应从以0.0为中心、标准差等于weight_scale的高斯分布中初始化。          #
        # 偏置应初始化为零。                                                       #
        # 所有权重和偏置都应存储在self.params字典中，                              #
        # 第一层的权重和偏置使用键'W1'和'b1'，第二层的权重和偏置使用'W2'和'b2'。   #
        ############################################################################
        # START OF YOUR CODE
        
        # 获取维度信息
        D, H, C = input_dim, hidden_dim, num_classes
        
        # 初始化第一层（affine）的权重和偏置
        # W1 形状: (D, H)
        self.params['W1'] = weight_scale * np.random.randn(D, H)
        # b1 形状: (H,)
        self.params['b1'] = np.zeros(H)
        
        # 初始化第二层（affine）的权重和偏置
        # W2 形状: (H, C)
        self.params['W2'] = weight_scale * np.random.randn(H, C)
        # b2 形状: (C,)
        self.params['b2'] = np.zeros(C)

        # END OF YOUR CODE
        ############################################################################


    def loss(self, X, y=None):
        """
        为一小批数据计算损失和梯度。

        输入:
        - X: 输入数据数组，形状为 (N, d_1, ..., d_k)
        - y: 标签数组，形状为 (N,)。y[i] 给出 X[i] 的标签。

        返回:
        如果y为None，则运行模型的测试时前向传播并返回：
        - scores: 形状为(N, C)的数组，给出分类得分，
                  其中scores[i, c]是X[i]在类别c上的得分。

        如果y不为None，则运行训练时的前向和反向传播并返回一个元组：
        - loss: 标量值，给出损失
        - grads: 与self.params具有相同键的字典，将参数名称映射到
                 损失对这些参数的梯度。
        """
        scores = None
        # 从参数字典中解包权重和偏置
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        ############################################################################
        # TODO: 实现两层网络的前向传播，计算X的类别得分，并将其存储在scores变量中。#
        ############################################################################
        # START OF YOUR CODE
        
        # 网络结构: affine -> relu -> affine
        
        # 第一层：affine_forward
        hidden_out_1, cache1 = affine_forward(X, W1, b1)
        
        # 激活层：relu_forward
        hidden_out_relu, cache_relu = relu_forward(hidden_out_1)
        
        # 第二层：affine_forward
        scores, cache2 = affine_forward(hidden_out_relu, W2, b2)
        
        # END OF YOUR CODE
        ############################################################################

        # 如果y为None，则我们处于测试模式，直接返回得分
        if y is None:
            return scores

        loss, grads = 0, {}
        ############################################################################
        # TODO: 实现两层网络的反向传播。将损失存储在loss变量中，梯度存储在grads字典中。#
        # 使用softmax计算数据损失，并确保grads[k]保存的是self.params[k]的梯度。  #
        # 不要忘记添加L2正则化！                                                    #
        #                                                                          #
        # 注意: 为确保您的实现与我们的匹配并通过自动化测试，                        #
        # 请确保您的L2正则化包含一个0.5的因子，以简化梯度的表达式。                #
        ############################################################################
        # START OF YOUR CODE
        
        # 1. 计算总损失 (数据损失 + 正则化损失)
        
        # 使用softmax_loss计算数据损失和初始梯度
        data_loss, dscores = softmax_loss(scores, y)
        
        # 计算正则化损失
        reg_loss = 0.5 * self.reg * (np.sum(W1**2) + np.sum(W2**2))
        
        # 总损失
        loss = data_loss + reg_loss
        
        # 2. 反向传播计算梯度
        
        # 第二层反向传播：affine_backward
        # 输入：dscores 和 cache2
        # 输出：dx (对第二层输入的梯度), dW2, db2
        dx2, dW2, db2 = affine_backward(dscores, cache2)
        
        # 激活层反向传播：relu_backward
        # 输入：dx2 和 cache_relu
        # 输出：dx_relu (对ReLU输入的梯度)
        dx_relu = relu_backward(dx2, cache_relu)
        
        # 第一层反向传播：affine_backward
        # 输入：dx_relu 和 cache1
        # 输出：dx (对第一层输入的梯度), dW1, db1
        dx1, dW1, db1 = affine_backward(dx_relu, cache1)
        
        # 3. 加上正则化项的梯度
        # 正则化项 0.5 * reg * sum(W^2) 对 W 的导数是 reg
        grads['W1'] = dW1
        grads['b1'] = db1
        grads['W2'] = dW2
        grads['b2'] = db2
        return loss, grads 

    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True



class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: Initialize the parameters of the network, storing all values in    #
        # the self.params dictionary. Store weights and biases for the first layer #
        # in W1 and b1; for the second layer use W2 and b2, etc. Weights should be #
        # initialized from a normal distribution centered at 0 with standard       #
        # deviation equal to weight_scale. Biases should be initialized to zero.   #
        #                                                                          #
        # When using batch normalization, store scale and shift parameters for the #
        # first layer in gamma1 and beta1; for the second layer use gamma2 and     #
        # beta2, etc. Scale parameters should be initialized to ones and shift     #
        # parameters should be initialized to zeros.                               #
        ############################################################################
        # 将输入层维度、隐藏层维度和输出层维度整合到一个列表中
        layer_dims = [input_dim] + hidden_dims + [num_classes]

        # 遍历所有层来初始化参数
        for i in range(self.num_layers):
            # W 和 b 的索引是从 1 开始的 (W1, b1, W2, b2, ...)
            layer_index = i + 1
            
            # 当前层的输入和输出维度
            prev_dim = layer_dims[i]
            current_dim = layer_dims[i+1]
            
            # 初始化权重 W：从均值为0，标准差为 weight_scale 的高斯分布中采样
            self.params[f'W{layer_index}'] = np.random.randn(prev_dim, current_dim) * weight_scale
            # 初始化偏置 b：为零向量
            self.params[f'b{layer_index}'] = np.zeros(current_dim)

            # 如果使用批归一化或层归一化，并且不是最后一层，则初始化 gamma 和 beta
            if self.normalization is not None and i < self.num_layers - 1:
                # 初始化缩放参数 gamma 为 1
                self.params[f'gamma{layer_index}'] = np.ones(current_dim)
                # 初始化平移参数 beta 为 0
                self.params[f'beta{layer_index}'] = np.zeros(current_dim)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # When using dropout we need to pass a dropout_param dictionary to each
        # dropout layer so that the layer knows the dropout probability and the mode
        # (train / test). You can pass the same dropout_param to each dropout layer.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # With batch normalization we need to keep track of running means and
        # variances, so we need to pass a special bn_param object to each batch
        # normalization layer. You should pass self.bn_params[0] to the forward pass
        # of the first batch normalization layer, self.bn_params[1] to the forward
        # pass of the second batch normalization layer, etc.
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for i in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for i in range(self.num_layers - 1)]

        # Cast all parameters to the correct datatype.
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Set train/test mode for batchnorm params and dropout param since they
        # behave differently during training and testing.
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode
        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the fully connected net, computing  #
        # the class scores for X and storing them in the scores variable.          #
        #                                                                          #
        # When using dropout, you'll need to pass self.dropout_param to each       #
        # dropout forward pass.                                                    #
        #                                                                          #
        # When using batch normalization, you'll need to pass self.bn_params[0] to #
        # the forward pass for the first batch normalization layer, pass           #
        # self.bn_params[1] to the forward pass for the second batch normalization #
        # layer, etc.                                                              #
        ############################################################################
        # 用于存储每层前向传播的缓存，以便在反向传播中使用
        caches = {}
        # 将输入 X 作为第0层的输出
        out = X

        # 循环遍历除最后一层外的所有层 (1 到 L-1)
        # 架构: {仿射 - [归一化] - ReLU - [Dropout]}
        for i in range(self.num_layers - 1):
            layer_index = i + 1
            W = self.params[f'W{layer_index}']
            b = self.params[f'b{layer_index}']
            
            # 仿射层
            out, caches[f'affine{layer_index}'] = affine_forward(out, W, b)
            
            # 归一化层 (批归一化或层归一化)
            if self.normalization is not None:
                gamma = self.params[f'gamma{layer_index}']
                beta = self.params[f'beta{layer_index}']
                if self.normalization == 'batchnorm':
                    out, caches[f'norm{layer_index}'] = batchnorm_forward(out, gamma, beta, self.bn_params[i])
                elif self.normalization == 'layernorm':
                    out, caches[f'norm{layer_index}'] = layernorm_forward(out, gamma, beta, self.bn_params[i])
            
            # ReLU 激活函数
            out, caches[f'relu{layer_index}'] = relu_forward(out)
            
            # Dropout 层
            if self.use_dropout:
                out, caches[f'dropout{layer_index}'] = dropout_forward(out, self.dropout_param)

        # 处理最后一层 (第 L 层)，它只有仿射层
        final_layer_index = self.num_layers
        W_final = self.params[f'W{final_layer_index}']
        b_final = self.params[f'b{final_layer_index}']
        scores, caches[f'affine{final_layer_index}'] = affine_forward(out, W_final, b_final)
        
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If test mode return early.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: Implement the backward pass for the fully connected net. Store the #
        # loss in the loss variable and gradients in the grads dictionary. Compute #
        # data loss using softmax, and make sure that grads[k] holds the gradients #
        # for self.params[k]. Don't forget to add L2 regularization!               #
        #                                                                          #
        # When using batch/layer normalization, you don't need to regularize the   #
        # scale and shift parameters.                                              #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
        ############################################################################
        # 1. 计算损失 (数据损失 + 正则化损失)
        # 使用 softmax_loss 函数计算数据损失和初始梯度
        data_loss, dscores = softmax_loss(scores, y)
        
        # 初始化正则化损失
        reg_loss = 0.0
        # 遍历所有权重矩阵，累加正则化项
        for i in range(self.num_layers):
            layer_index = i + 1
            W = self.params[f'W{layer_index}']
            reg_loss += 0.5 * self.reg * np.sum(W * W)
            
        # 总损失
        loss = data_loss + reg_loss
        
        # 2. 反向传播
        # 从最后一层开始
        dout = dscores
        
        # 反向传播通过最后一层 (只有仿射层)
        final_layer_index = self.num_layers
        affine_cache_final = caches[f'affine{final_layer_index}']
        dout, dW, db = affine_backward(dout, affine_cache_final)
        grads[f'W{final_layer_index}'] = dW + self.reg * self.params[f'W{final_layer_index}']
        grads[f'b{final_layer_index}'] = db
        
        # 循环反向传播通过其余层 (L-1 到 1)
        for i in range(self.num_layers - 2, -1, -1):
            layer_index = i + 1

            # Dropout 反向传播
            if self.use_dropout:
                dropout_cache = caches[f'dropout{layer_index}']
                dout = dropout_backward(dout, dropout_cache)
            
            # ReLU 反向传播
            relu_cache = caches[f'relu{layer_index}']
            dout = relu_backward(dout, relu_cache)
            
            # 归一化反向传播
            if self.normalization is not None:
                norm_cache = caches[f'norm{layer_index}']
                if self.normalization == 'batchnorm':
                    dout, dgamma, dbeta = batchnorm_backward_alt(dout, norm_cache)
                elif self.normalization == 'layernorm':
                    dout, dgamma, dbeta = layernorm_backward(dout, norm_cache)
                grads[f'gamma{layer_index}'] = dgamma
                grads[f'beta{layer_index}'] = dbeta
            
            # 仿射层反向传播
            affine_cache = caches[f'affine{layer_index}']
            dout, dW, db = affine_backward(dout, affine_cache)
            # 加上正则化梯度
            grads[f'W{layer_index}'] = dW + self.reg * self.params[f'W{layer_index}']
            grads[f'b{layer_index}'] = db
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads


    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True