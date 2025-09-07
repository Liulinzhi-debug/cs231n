from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    # compute the loss and the gradient
    num_classes = W.shape[1]
    num_train = X.shape[0]
    for i in range(num_train):
        scores = X[i].dot(W)

        # compute the probabilities in numerically stable way
        scores -= np.max(scores)
        p = np.exp(scores)
        p /= p.sum()  # normalize

        loss -= np.log(p[y[i]])  # negative log probability is the loss

        # #############################################################################
        # TODO: Compute the gradient of the loss function and store it dW.          #
        # #############################################################################
        # START OF YOUR CODE
        
        # Calculate gradient for the scores
        d_scores = p.copy()  # Start with the probabilities vector
        d_scores[y[i]] -= 1   # Subtract 1 from the correct class's probability
        
        # Backpropagate the gradient to W
        # The gradient for dW for a single sample is the outer product of
        # the input vector X[i] and the scores gradient d_scores
        dW += np.outer(X[i], d_scores)

        # END OF YOUR CODE
        # #############################################################################


    # Average the loss and the gradient over the number of training examples
    loss /= num_train
    dW /= num_train
    
    # Add regularization to the loss and gradient
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W

    return loss, dW


import numpy as np

def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)
    num_train = X.shape[0]

    #############################################################################
    # TODO: Implement a vectorized version of the softmax loss.                 #
    #############################################################################
    # START OF YOUR CODE
    
    # 1. 计算得分矩阵 S = XW
    scores = X.dot(W)  # Shape: (N, C)
    
    # 2. 数值稳定性处理
    scores -= np.max(scores, axis=1, keepdims=True)
    
    # 3. 计算概率矩阵 P
    #    首先取指数，然后按行归一化
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True) # Shape: (N, C)
    
    # 4. 计算损失 L
    #    使用高级索引选取每个样本的正确类别的概率
    correct_log_probs = -np.log(probs[np.arange(num_train), y])
    
    #    计算数据损失（平均值）
    data_loss = np.sum(correct_log_probs) / num_train
    
    #    加上正则化损失
    reg_loss = reg * np.sum(W * W)
    loss = data_loss + reg_loss
    
    # END OF YOUR CODE
    #############################################################################


    #############################################################################
    # TODO: Implement a vectorized version of the gradient for the softmax loss.#
    #############################################################################
    # START OF YOUR CODE
    
    # 1. 计算损失对得分的梯度 dScores = P - Y_one-hot
    d_scores = probs.copy() # Shape: (N, C)
    d_scores[np.arange(num_train), y] -= 1
    
    # 2. 反向传播计算 dW = X^T * dScores
    dW = X.T.dot(d_scores)
    
    # 3. 对梯度求平均并加上正则化项的梯度
    dW /= num_train
    dW += 2 * reg * W
    
    # END OF YOUR CODE
    #############################################################################

    return loss, dW
