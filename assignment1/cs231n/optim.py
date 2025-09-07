import numpy as np

"""
This file implements various first-order update rules that are commonly used
for training neural networks. Each update rule accepts current weights and the
gradient of the loss with respect to those weights and produces the next set of
weights. Each update rule has the same interface:

def update(w, dw, config=None):

Inputs:
  - w: A numpy array giving the current weights.
  - dw: A numpy array of the same shape as w giving the gradient of the
    loss with respect to w.
  - config: A dictionary containing hyperparameter values such as learning
    rate, momentum, etc. If the update rule requires caching values over many
    iterations, then config will also hold these cached values.

Returns:
  - next_w: The next point after the update.
  - config: The config dictionary to be passed to the next iteration of the
    update rule.

NOTE: For most update rules, the default learning rate will probably not
perform well; however the default values of the other hyperparameters should
work well for a variety of different problems.

For efficiency, update rules may perform in-place updates, mutating w and
setting next_w equal to w.
"""


def sgd(w, dw, config=None):
    """
    Performs vanilla stochastic gradient descent.

    config format:
    - learning_rate: Scalar learning rate.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)

    w -= config["learning_rate"] * dw
    return w, config


import numpy as np

def sgd_momentum(w, dw, config=None):
    """
    使用动量（momentum）执行随机梯度下降。

    config 格式:
    - learning_rate: 标量学习率。
    - momentum: 0到1之间的标量，给出动量值。
      将 momentum 设置为 0 会退化为普通的 SGD。
    - velocity: 一个与 w 和 dw 形状相同的 numpy 数组，用于存储梯度的
      移动平均值。
    """
    if config is None:
        config = {}
    # 设置默认学习率
    config.setdefault("learning_rate", 1e-2)
    # 设置默认动量系数
    config.setdefault("momentum", 0.9)
    # 获取当前速度 v，如果不存在则初始化为零向量
    v = config.get("velocity", np.zeros_like(w))

    next_w = None
    ###########################################################################
    # TODO: 实现动量更新公式。将更新后的值存储在 next_w 变量中。            #
    # 你也应该使用并更新速度 v。                                            #
    ###########################################################################
    # --- 代码开始 ---
    
    # 1. 更新速度 v (velocity)
    # 核心思想是，当前的速度是上一步速度的衰减值，加上当前梯度的影响。
    # v_new = momentum * v_old - learning_rate * dw
    v = config["momentum"] * v - config["learning_rate"] * dw
    
    # 2. 使用速度 v 来更新参数 w
    # next_w = w + v_new
    next_w = w + v

    # --- 代码结束 ---
    ###########################################################################
    #                           代码结束                                      #
    ###########################################################################
    # 存储更新后的速度，以便下一次迭代使用
    config["velocity"] = v

    return next_w, config

import numpy as np

def rmsprop(w, dw, config=None):
    """
    使用 RMSProp 更新规则。该规则使用梯度平方值的移动平均值
    来为每个参数设置自适应的学习率。

    config 格式:
    - learning_rate: 标量学习率。
    - decay_rate: 0到1之间的标量，表示平方梯度缓存的衰减率。
    - epsilon: 一个很小的标量，用于平滑以避免除以零。
    - cache: 梯度的二阶矩的移动平均值。
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    config.setdefault("decay_rate", 0.99)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("cache", np.zeros_like(w))

    next_w = None
    ###########################################################################
    # TODO: 实现 RMSprop 更新公式，将 w 的下一个值存储在 next_w 变量中。      #
    # 不要忘记更新存储在 config['cache'] 中的缓存值。                         #
    ###########################################################################
    # --- 代码开始 ---
    
    # 获取超参数和缓存
    learning_rate = config["learning_rate"]
    decay_rate = config["decay_rate"]
    epsilon = config["epsilon"]
    cache = config["cache"]

    # 1. 更新缓存（cache），即梯度平方的移动平均值
    # cache = decay_rate * cache_old + (1 - decay_rate) * dw^2
    cache = decay_rate * cache + (1 - decay_rate) * (dw**2)
    
    # 2. 更新权重 w
    # w_new = w_old - learning_rate * dw / (sqrt(cache) + epsilon)
    next_w = w - learning_rate * dw / (np.sqrt(cache) + epsilon)
    
    # 存储更新后的缓存以便下次迭代使用
    config["cache"] = cache

    # --- 代码结束 ---
    ###########################################################################
    #                           代码结束                                      #
    ###########################################################################

    return next_w, config

def adam(w, dw, config=None):
    """
    使用 Adam 更新规则。该规则结合了梯度及其平方的移动平均值，
    并包含一个偏差校正项。

    config 格式:
    - learning_rate: 标量学习率。
    - beta1: 梯度一阶矩移动平均值的衰减率。
    - beta2: 梯度二阶矩移动平均值的衰减率。
    - epsilon: 一个很小的标量，用于平滑以避免除以零。
    - m: 梯度的移动平均值（一阶矩）。
    - v: 梯度平方的移动平均值（二阶矩）。
    - t: 迭代次数。
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-3)
    config.setdefault("beta1", 0.9)
    config.setdefault("beta2", 0.999)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("m", np.zeros_like(w))
    config.setdefault("v", np.zeros_like(w))
    config.setdefault("t", 0)

    next_w = None
    ###########################################################################
    # TODO: 实现 Adam 更新公式，将 w 的下一个值存储在 next_w 变量中。         #
    # 不要忘记更新存储在 config 中的 m, v, 和 t 变量。                      #
    #                                                                         #
    # 注意：为了匹配参考输出，请在使用 t 进行任何计算之前先修改 t。             #
    ###########################################################################
    # --- 代码开始 ---

    # 获取超参数和状态变量
    learning_rate = config["learning_rate"]
    beta1 = config["beta1"]
    beta2 = config["beta2"]
    epsilon = config["epsilon"]
    m = config["m"]
    v = config["v"]
    t = config["t"]

    # 1. 迭代次数加一 (按照提示，先更新 t)
    t += 1
    
    # 2. 更新梯度的一阶矩估计 m (动量项)
    # m_t = beta1 * m_{t-1} + (1 - beta1) * dw
    m = beta1 * m + (1 - beta1) * dw
    
    # 3. 更新梯度的二阶矩估计 v (类似RMSProp项)
    # v_t = beta2 * v_{t-1} + (1 - beta2) * (dw^2)
    v = beta2 * v + (1 - beta2) * (dw**2)
    
    # 4. 计算偏差校正后的一阶矩和二阶矩估计
    # 因为 m 和 v 初始化为0，在训练初期它们会偏向于0，需要进行校正
    m_hat = m / (1 - beta1**t)
    v_hat = v / (1 - beta2**t)
    
    # 5. 更新权重 w
    # w_new = w_old - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
    next_w = w - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
    
    # 存储更新后的状态变量
    config["m"] = m
    config["v"] = v
    config["t"] = t
    
    # --- 代码结束 ---
    ###########################################################################
    #                           代码结束                                      #
    ###########################################################################

    return next_w, config