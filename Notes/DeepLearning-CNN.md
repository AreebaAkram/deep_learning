# Deep Learning
Deep learning is a branch of machine learning that uses multi-layered artificial neural networks to automatically learn complex patterns from large amounts of data
deep learning involves training of neural networks.

## Evolution from single perceptron to Multiple layer perceptrons:
First simple neural network with a single layer could only solve linearly separable problems, failed on complex tasks
While, MLPs introduced hidden layers and non-linear activation functions, Enabled modeling of non-linear relationships, Trained effectively using backpropagation

## 1.Feed-forward neural network:
They are the simplest type of ANN, where data flows in one direction from input to output. It is used for basic tasks like classification.

## Convolutional Neural network:
They are specialized for processing grid-like data, such as images. CNNs use convolutional layers to detect spatial hierarchies, making them ideal for computer vision tasks.

## Recurrent neural networks:
They are able to process sequential data, such as time series and natural language. RNNs have loops to retain information over time, enabling applications like language modeling and speech recognition. Variants like LSTMs and GRUs address vanishing gradient issues.

### Weights and bias:
weights tell the model "how imp the feature is", without it model can take every feature at same priority. it is also a linear transformation, it's like multiplying a scalar to a vector.
Bias tells "how imp the neuron is". Bias allows it to adjust the calculation independently of the input values.
both introduces affine transformation (linear transformation + translation), Unlike a pure linear transformation, it can shift the origin and change angles or lengths, while always keeping straight lines straight and parallel lines parallel.

### Activation fun:
It transforms the neuron's weighted sum using a nonlinear mathematical relationship. This allows neural networks to learn relationships that cannot be represented by a simple linear equation.

### Tensors:
A PyTorch tensor (torch.Tensor) is the core multi-dimensional array data structure in PyTorch used to store and manipulate numerical data. Similar to NumPy ndarrays, tensors encode model inputs, outputs, and parameters, but add two key capabilities: hardware acceleration (running on GPUs, MPS, or XPUs) and built-in automatic differentiation (autograd) for training neural networks.
Our data will converted to NumPy array format after scaling. PyTorch neural networks work with tensors.
A tensor is PyTorch's data structure for storing numerical values. You can think of it as an array that PyTorch can use for neural network computations and gradient calculations.


### Autograd:
Autograd automatically calculates gradients for model parameters. These gradients tell the optimizer how to adjust weights and biases to reduce the loss.

1. Training loops
A training loop is the process of repeatedly showing training data to a model, calculating its errors, and updating its parameters.

Two terms are important:
- Epoch: One complete pass through the training dataset.
- Batch: A smaller group of training samples processed together.

Regularization refers to techniques that help reduce overfitting and improve a model's ability to generalize to unseen data.
L1 and L2 regularization add a penalty to the loss function to discourage certain weight configurations.
L1 adds the absolute values of weights to the original loss. -> setup manually
L2 adds the squared values of weights to the original loss.  -> weight_decay=0.01

Dropout is another regularization technique used to reduce overfitting.
The basic idea: During training, Dropout randomly disables some neurons so the network cannot rely too heavily on particular neurons.

Technique	Main purpose
L1	Encourage sparse weights
L2	Discourage excessively large weights
Dropout	Prevent excessive dependence on particular neurons

training mode: model.train()
and evaluation mode : model.eval()

### Batch normalization:
a neural network passes data through layers, and each layer produces outputs. Those outputs are called activations.

### learning rate
Learning Rate Scheduler.
- optimizer: The optimizer whose learning rate will be adjusted.
- mode="min": We want validation loss to decrease.
- factor=0.5: Reduce the learning rate to half its current value.
- patience=5: Wait five epochs without improvement before reducing it.

### Early stopping:
Early Stopping automatically stops training when validation performance stops improving.

### Hyperparameter tuning:
When building your neural network, you choose certain values before training begins.
These are called hyperparameters.
Hyperparameter tuning is the process of testing different combinations to find settings that produce better validation performance.


# CNN:
A CNN is a neural network that learns to recognize visual patterns by applying filters to image data.
Input Image
    ↓
Convolutional Layer
    ↓
Activation Function (ReLU)
    ↓
Pooling Layer
    ↓
More Convolutional Layers
    ↓
Flatten
    ↓
Fully Connected Layers
    ↓
Output Prediction

normal neural network expects a one-dimensional input, so we could flatten this image:
\[
28 \times 28 = 784
\]

That gives us 784 input features.

We could then pass those features through Linear layers, just as we did with the Breast Cancer dataset.

But there is a problem.

Flattening an image removes its explicit two-dimensional arrangement.

For example, a pixel has neighboring pixels above, below, left, and right. Those spatial relationships help identify shapes and patterns.

A normal fully connected network doesn't automatically take advantage of this local spatial structure.

CNNs are designed to address this problem.

Pooling reduces the spatial dimensions of feature maps while retaining important information.Max Pooling selects the largest value. Max pooling reduces height and width by half.
- in_channels=1: The input is a grayscale image.
- out_channels=16: The layer has 16 filters.
- kernel_size=3: Each filter has a spatial size of 3 × 3.
A channel represents one layer of image information. grayscale -> 1, RGB -> 3
Each neuron produces a raw score called a logit.
1. Input: Receives an image.
2. Convolution: Extracts useful patterns.
3. ReLU: Introduces nonlinearity.
4. Pooling: Reduces spatial dimensions.
5. Additional convolution layers: Learn more complex features.
6. Flatten: Converts feature maps into a vector.
7. Fully connected layers: Combine extracted features.
8. Output: Produces class scores.


A fully connected layer is a layer in which every neuron receives input from every output of the previous layer.
- Convolutional layers extract features from images.
- Fully connected layers use those extracted features to make predictions.

Concept:	What you should understand
Convolution:	How filters extract image patterns
Filters/kernels:	How weights detect useful features
Feature maps:	Outputs produced by convolution
Channels:	Grayscale vs RGB image representation
Stride:	How far filters move
Padding:	How borders preserve spatial dimensions
Pooling:	How spatial dimensions are reduced
Flattening:	How feature maps become vectors
Fully connected layers:	How extracted features are combined
ReLU:	How nonlinearity is introduced
CrossEntropyLoss:	How multiclass prediction error is calculated


#### batch norm and dropout
For CNNs:
- BatchNorm2d normalizes feature maps across the batch and spatial dimensions, separately for each channel.
- Dropout2d is another option that drops entire feature-map channels rather than individual activations.

### What is data augmentation?
Data augmentation creates modified versions of existing training images so the model learns to recognize the same object under slightly different conditions.
- Original image: The actual training example.
- Augmented image: A modified version of that example, with the same label.
- Without augmentation, a CNN may become too dependent on the exact appearance and positioning of training images.

## Transfer Learning with ResNet
Transfer learning in deep learning is the practice of taking a neural network already trained on a massive dataset (the source task) and adapting it to a new, related problem (the target task) instead of starting from random weights
-> Transfer learning is a technique where a model trained on one task is reused for a related task, especially when the new task has limited data.

convolutional neural network with residual connections.

A residual connection allows information to bypass one or more layers through a shortcut. This helps train deeper networks by making it easier for gradients to flow backward.
Lower layers capture general features such as edges and textures, while higher layers capture task-specific complex patterns.

### Two variants:
• Feature extraction: Freeze the pre-trained base layers so their weights stay fixed, swap out the final classification/output head, and train only the new head on your dataset.
• Fine-tuning: Unfreeze some or all of the pre-trained layers and continue training with a small learning rate so representations adjust gently without wiping out what the model already knows.
 Fine-tuning much more of the network (or even training from scratch if the domain is totally mismatched) often pays off.

#### Domains:
 • Computer vision: Backbones pre-trained on ImageNet (such as ResNet, MobileNetV2, VGG, or YOLO) adapted for medical imaging, inspection, or object detection.
• NLP & text: Transformer models (like BERT or GPT families) adapted for classification, QA, or domain-specific extraction.

## Vanishing gradient
The vanishing gradient problem happens during neural network training when the error signals (gradients) shrink exponentially as they travel backward from the output layer to the earlier layers, leaving early weights barely updated and stalling learning.
