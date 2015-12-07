In this tutorial we will look at two different ways we can train a convolutional neural network on MNIST digits. These two different ways are through the "batch iterators" that WekaLasagne provides. Batch iterators are classes in nolearn that provide batches of data to the network for training. The simplest (and default) batch iterator in nolearn simply takes in a dataset and feeds slices of it to the network's train function, e.g. `train_network(X[batch_size*0 : 1*batch_size])`, `train_network(X[batch_size*1 : 2*batch_size])`, etc. until the entire dataset has been processed (i.e., one epoch has passed). In the next epoch, the batch iterator simply does the same thing. In WekaLasagne this is called `BatchIterator`. We also have a class called `ShufflingBatchIterator`, where before every epoch, we randomly shuffle the dataset (i.e., mini-batch stochastic gradient descent).

The first batch iterator we will look at is `ReshapeBatchIterator`. In WEKA, each instance is represented as a flat feature vector, and so by default we cannot make use of things like 2D convolution and max-pooling. What `ReshapeBatchIterator` does is reshape instances into 2D matrices (rather than 1D vectors).

An example usage of this is in `mnist_conv_reshape_iterator.sh` in the `scripts` directory:

```
java -Xmx6g weka.Run .LasagneNet \
    -S 1 \
    -layer ".Conv2DLayer -filter_size_x 5 -filter_size_y 5 -num_filters 10 -nonlinearity .Rectify" \
    -layer ".MaxPool2DLayer -pool_size_x 2 -pool_size_y 2" \
    -layer ".Conv2DLayer -filter_size_x 3 -filter_size_y 3 -num_filters 10 -nonlinearity .Rectify" \
    -layer ".MaxPool2DLayer -pool_size_x 2 -pool_size_y 2" \
    -layer ".DenseLayer -num_units 10 -nonlinearity \"weka.lasagne.nonlinearities.Rectify \"" \
    -loss ".CategoricalCrossEntropy -l1 0.0 -l2 0.0" \
    -update ".Adagrad -learning_rate 0.1 -epsilon 1.0E-6" \
    -epochs 10 \
    -batch_iterator ".ReshapeBatchIterator -batch_size 128 -width 28 -height 28" \
    -eval_size 0.0 \
    -out_file /tmp/out.log \
    -t ../datasets/mnist.arff \
    -no-cv
```

We then obtaining the following results:

```
# Neural Network with 3790 learnable parameters

## Layer information

  #  name    size
---  ------  --------
  0  input   1x28x28
  1  layer1  10x24x24
  2  layer2  10x12x12
  3  layer3  10x10x10
  4  layer4  10x5x5
  5  layer5  10
  6  output  10

  epoch    train loss    valid loss    train/val    valid acc  dur
-------  ------------  ------------  -----------  -----------  ------
      1       1.87770       1.61350      1.16374      0.37364  10.17s
      2       1.06304       0.91995      1.15553      0.67636  10.79s
      3       0.56544       0.54210      1.04304      0.83545  10.61s
      4       0.37969       0.45836      0.82836      0.87182  10.39s
      5       0.30734       0.42818      0.71780      0.87636  10.80s
      6       0.26632       0.39938      0.66683      0.88000  10.32s
      7       0.24157       0.36755      0.65724      0.88636  10.21s
      8       0.22341       0.34250      0.65229      0.88636  10.76s
      9       0.20926       0.32747      0.63902      0.89182  11.74s
     10       0.19851       0.31474      0.63070      0.89818  10.83s

Time taken to build model: 113.2 seconds
Time taken to test model on training data: 7.26 seconds

=== Error on training data ===

Correctly Classified Instances        9398               93.98   %
Incorrectly Classified Instances       602                6.02   %
Kappa statistic                          0.9331
Mean absolute error                      0.0198
Root mean squared error                  0.096
Relative absolute error                 10.9771 %
Root relative squared error             31.9965 %
Coverage of cases (0.95 level)          98.6    %
Mean rel. region size (0.95 level)      13.95   %
Total Number of Instances            10000


=== Detailed Accuracy By Class ===

                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.966    0.002    0.982      0.966    0.974      0.972    0.999     0.996     0
                 0.974    0.005    0.960      0.974    0.967      0.962    0.999     0.990     1
                 0.953    0.008    0.928      0.953    0.940      0.933    0.997     0.982     2
                 0.959    0.008    0.928      0.959    0.944      0.937    0.999     0.990     3
                 0.953    0.004    0.964      0.953    0.959      0.954    0.998     0.988     4
                 0.917    0.010    0.904      0.917    0.910      0.902    0.996     0.973     5
                 0.961    0.003    0.974      0.961    0.967      0.964    0.999     0.992     6
                 0.880    0.004    0.964      0.880    0.920      0.913    0.995     0.974     7
                 0.889    0.007    0.932      0.889    0.910      0.901    0.993     0.966     8
                 0.940    0.016    0.868      0.940    0.902      0.892    0.995     0.964     9
Weighted Avg.    0.940    0.007    0.941      0.940    0.940      0.933    0.997     0.982


=== Confusion Matrix ===

    a    b    c    d    e    f    g    h    i    j   <-- classified as
  947    1    1    0    3    4    4    1    8   11 |    a = 0
    0 1105    1   18    0    0    2    0    9    0 |    b = 1
    2   15  983    6    5    1    2   16    1    1 |    c = 2
    0    2   16  969    0   10    0    5    4    4 |    d = 3
    0    0    0    4  936    2   11    0    1   28 |    e = 4
    0    1    0   14    1  818    6    0   23   29 |    f = 5
    3   10    0    0    7   13  921    0    4    0 |    g = 6
    1    0   55   11    1    0    0  905    4   51 |    h = 7
    4   17    2   16    1   43    0    5  866   20 |    i = 8
    7    0    1    6   17   14    0    7    9  948 |    j = 9
```