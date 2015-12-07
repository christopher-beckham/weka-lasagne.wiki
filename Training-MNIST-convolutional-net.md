In this tutorial we will look at two different ways we can train a convolutional neural network on MNIST digits. These two different ways are through the "batch iterators" that WekaLasagne provides. Batch iterators are classes in nolearn that provide batches of data to the network for training. The simplest (and default) batch iterator in nolearn simply takes in a dataset and feeds slices of it to the network's train function, e.g. `train_network(X[batch_size*0 : 1*batch_size])`, `train_network(X[batch_size*1 : 2*batch_size])`, etc. until the entire dataset has been processed (i.e., one epoch has passed). In the next epoch, the batch iterator simply does the same thing. In WekaLasagne this is called `BatchIterator`. We also have a class called `ShufflingBatchIterator`, where before every epoch, we randomly shuffle the dataset (i.e., mini-batch stochastic gradient descent).

The first batch iterator we will look at is `ReshapeBatchIterator`. In WEKA, each instance is represented as a flat feature vector, and so by default we cannot make use of things like 2D convolution and max-pooling. What `ReshapeBatchIterator` does is reshape instances into 2D matrices, given the desired number of columns and rows (width and height, respectively). For example, suppose we wanted to use `ReshapeBatchIterator` with the Iris dataset (`datasets/iris.arff`). Suppose our batch size is 5 (`-batch_size 5`). The first batch of data that arrives to the iterator will look like this:

```
x = [5.1,3.5,1.4,0.2], y = Iris-setosa
x = [4.9,3.0,1.4,0.2], y = Iris-setosa
x = [4.7,3.2,1.3,0.2], y = Iris-setosa
x = [4.6,3.1,1.5,0.2], y = Iris-setosa
x = [5.0,3.6,1.4,0.2], y = Iris-setosa
x = [5.4,3.9,1.7,0.4], y = Iris-setosa
x = [4.6,3.4,1.4,0.3], y = Iris-setosa
x = [5.0,3.4,1.5,0.2], y = Iris-setosa
x = [4.4,2.9,1.4,0.2], y = Iris-setosa
x = [4.9,3.1,1.5,0.1], y = Iris-setosa
```

Now suppose we want to reshape the data such that the number of columns and rows is 2 and 2, respectively (`-width 2 -height 2`). We then get the following:

```
x = [ [5.1,3.5] , [1.4,0.2] ], y = Iris-setosa
x = [ [4.9,3.0] , [1.4,0.2] ], y = Iris-setosa
...
x = [ [4.9,3.1] , [1.5,0.1] ], y = Iris-setosa
```

An example usage of this is in `mnist_conv_reshape_iterator.sh` in the `scripts` directory, where we reshape the 784-dimensional feature vector into a 28 x 28 matrix:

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
    -eval_size 0.1 \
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

Another batch iterator we will look at is the `ImageBatchIterator`. This iterator expects an ARFF file consisting of two attributes: the filename (string), and the class (see `datasets/mnist.meta.arff`). The image batch iterator receives a batch of filenames and converts them into images (matrices) before feeding them into the network training function. For example, if we look at `mnist.meta.arff`, we see that the first 10 instances are:

```
0_c7.gif,7
1000_c9.gif,9
1001_c0.gif,0
1002_c2.gif,2
1003_c5.gif,5
1004_c1.gif,1
1005_c9.gif,9
1006_c7.gif,7
1007_c8.gif,8
1008_c1.gif,1
```

Suppose the batch size is 5 (i.e., `-batch_size 5`), the width and height is 28 (`-height 28 -width 28`), and the prefix is some string that converts the filename of the image into an absolute path. Then, the first batch the iterator will receive is this:

```
x = [1000_c9.gif, 1001_c0.gif, 1002_c2.gif, c003_c5.gif, 1004_c1.gif]
y = [9, 0, 2, 5, 1]
```

Which becomes:

```
x = [prefix/1000_c9.gif, prefix/1001_c0.gif, ..., prefix/1004_c1.gif]
y = [9, 0, 2, 5, 1]
```

Which is then converted to:

```
x = [ [28 x 28 image], [28 x 28 image], [28 x 28 image], [28 x 28 image], [28 x 28 image] ]
y = [9, 0, 2, 5, 1]
```

Note however that the width and height is not used in any way to load the image -- we have to specify the width and height for the sake of initialising the input layer of our network.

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
    -batch_iterator ".ImageBatchIterator -batch_size 128 -width 28 -height 28 -prefix \"/Users/cjb60/github/weka-lasagne/datasets/mnist-data\"" \
    -eval_size 0.1 \
    -out_file /tmp/out.log \
    -t ../datasets/mnist.meta.arff \
    -no-cv
```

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
      1       1.43550       1.31702      1.08996      0.58273  18.18s
      2       0.61075       0.71229      0.85745      0.79091  16.41s
      3       0.43866       0.54606      0.80332      0.85545  16.49s
      4       0.34204       0.45449      0.75258      0.87636  15.32s
      5       0.28565       0.42328      0.67485      0.89000  15.40s
      6       0.25439       0.37961      0.67014      0.89818  15.32s
      7       0.23214       0.35288      0.65785      0.90091  15.65s
      8       0.21598       0.32094      0.67297      0.91000  15.36s
      9       0.20256       0.30564      0.66275      0.91545  15.87s
     10       0.19248       0.29206      0.65903      0.91818  15.17s

Time taken to build model: 163.45 seconds
Time taken to test model on training data: 8.57 seconds

=== Error on training data ===

Correctly Classified Instances        9348               93.48   %
Incorrectly Classified Instances       652                6.52   %
Kappa statistic                          0.9275
Quadratic Weighted Kappa 0.9378047845808677Mean absolute error                      0.0196
Root mean squared error                  0.0994
Relative absolute error                 10.918  %
Root relative squared error             33.1351 %
Coverage of cases (0.95 level)          98.6    %
Mean rel. region size (0.95 level)      13.696  %
Total Number of Instances            10000


=== Detailed Accuracy By Class ===

                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.963    0.004    0.962      0.963    0.963      0.959    0.999     0.988     0
                 0.956    0.001    0.990      0.956    0.973      0.969    0.999     0.995     1
                 0.909    0.003    0.968      0.909    0.938      0.931    0.997     0.984     2
                 0.946    0.012    0.899      0.946    0.922      0.913    0.997     0.979     3
                 0.965    0.006    0.950      0.965    0.958      0.953    0.999     0.990     4
                 0.934    0.013    0.876      0.934    0.904      0.895    0.995     0.970     5
                 0.959    0.007    0.937      0.959    0.948      0.942    0.998     0.988     6
                 0.910    0.004    0.964      0.910    0.936      0.929    0.998     0.985     7
                 0.902    0.011    0.895      0.902    0.899      0.888    0.993     0.963     8
                 0.904    0.011    0.903      0.904    0.903      0.893    0.994     0.966     9
Weighted Avg.    0.935    0.007    0.936      0.935    0.935      0.928    0.997     0.981


=== Confusion Matrix ===

    a    b    c    d    e    f    g    h    i    j   <-- classified as
  944    0    1    4    2    8   12    1    7    1 |    a = 0
    0 1085    3    9    1    1    6    0   29    1 |    b = 1
   16    2  938   29    8    2   13   10   13    1 |    c = 2
    1    1    4  955    0   32    1    8    8    0 |    d = 3
    0    2    0    0  948    0   14    0    2   16 |    e = 4
    4    0    1   24    0  833    7    0   13   10 |    f = 5
    3    1    0    0    8   16  919    0   11    0 |    g = 6
    0    1   17   17    1    1    0  935    5   51 |    h = 7
    0    4    5   20    5   30    9    4  879   18 |    i = 8
   13    0    0    4   25   28    0   12   15  912 |    j = 9
```

As of time of writing, the `wekaPython` package (that this package relies on) constructs the NumPy version of the dataset in memory which means there are two versions of the dataset in memory. Therefore, for the sake of performance, for a large dataset `ImageBatchIterator` is preferred to `ReshapeBatchIterator`.