# SCSF control: equal-norm (EQNORM) positive/negative features.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scsf_config import (load_config, init_runtime, pair_batch, stdnorm, standardnorm, L2norm, triangle, EvaluationConfig, CustomStepLR)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import Adam,AdamW
from torch.optim.lr_scheduler import ExponentialLR, StepLR, LinearLR, CosineAnnealingLR
import torchvision.datasets as datasets

import torch.nn.functional as F
import torch.nn.init as init
import matplotlib.pyplot as plt

import torchvision
from torchvision.transforms import transforms, ToPILImage
from torch.utils.data import TensorDataset, DataLoader, Dataset, random_split,Subset
import argparse
import time

import numpy as np
from numpy import fft 
import math
import json
import os
import sys
from PIL import Image
# Seed the run and configure deterministic backends
init_runtime()
# Define the two sets of transformations

transform_train = transforms.Compose([
                transforms.RandomCrop(64, padding=2),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
            ])

transform_test = transforms.Compose([
                #transforms.RandomCrop(96, padding=4),
                #transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
            ])

# Define the custom CIFAR-10 dataset


class TinyImageNet(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.Train = train
        self.root_dir = root
        self.transform = transform
        self.train_dir = os.path.join(self.root_dir, "train")
        self.val_dir = os.path.join(self.root_dir, "val")

        if (self.Train):
            self._create_class_idx_dict_train()
        else:
            self._create_class_idx_dict_val()

        self._make_dataset(self.Train)

        words_file = os.path.join(self.root_dir, "words.txt")
        wnids_file = os.path.join(self.root_dir, "wnids.txt")

        self.set_nids = set()

        with open(wnids_file, 'r') as fo:
            data = fo.readlines()
            for entry in data:
                self.set_nids.add(entry.strip("\n"))

        self.class_to_label = {}
        with open(words_file, 'r') as fo:
            data = fo.readlines()
            for entry in data:
                words = entry.split("\t")
                if words[0] in self.set_nids:
                    self.class_to_label[words[0]] = (words[1].strip("\n").split(","))[0]

    def _create_class_idx_dict_train(self):
        if sys.version_info >= (3, 5):
            classes = [d.name for d in os.scandir(self.train_dir) if d.is_dir()]
        else:
            classes = [d for d in os.listdir(self.train_dir) if os.path.isdir(os.path.join(self.train_dir, d))]
        classes = sorted(classes)
        num_images = 0
        for root, dirs, files in os.walk(self.train_dir):
            for f in files:
                if f.endswith(".JPEG"):
                    num_images = num_images + 1

        self.len_dataset = num_images;

        self.tgt_idx_to_class = {i: classes[i] for i in range(len(classes))}
        self.class_to_tgt_idx = {classes[i]: i for i in range(len(classes))}

    def _create_class_idx_dict_val(self):
        val_image_dir = os.path.join(self.val_dir, "images")
        if sys.version_info >= (3, 5):
            images = [d.name for d in os.scandir(val_image_dir) if d.is_file()]
        else:
            images = [d for d in os.listdir(val_image_dir) if os.path.isfile(os.path.join(self.train_dir, d))]
        val_annotations_file = os.path.join(self.val_dir, "val_annotations.txt")
        self.val_img_to_class = {}
        set_of_classes = set()
        with open(val_annotations_file, 'r') as fo:
            entry = fo.readlines()
            for data in entry:
                words = data.split("\t")
                self.val_img_to_class[words[0]] = words[1]
                set_of_classes.add(words[1])

        self.len_dataset = len(list(self.val_img_to_class.keys()))
        classes = sorted(list(set_of_classes))
        # self.idx_to_class = {i:self.val_img_to_class[images[i]] for i in range(len(images))}
        self.class_to_tgt_idx = {classes[i]: i for i in range(len(classes))}
        self.tgt_idx_to_class = {i: classes[i] for i in range(len(classes))}

    def _make_dataset(self, Train=True):
        self.images = []
        if Train:
            img_root_dir = self.train_dir
            list_of_dirs = [target for target in self.class_to_tgt_idx.keys()]
        else:
            img_root_dir = self.val_dir
            list_of_dirs = ["images"]

        for tgt in list_of_dirs:
            dirs = os.path.join(img_root_dir, tgt)
            if not os.path.isdir(dirs):
                continue

            for root, _, files in sorted(os.walk(dirs)):
                for fname in sorted(files):
                    if (fname.endswith(".JPEG")):
                        path = os.path.join(root, fname)
                        if Train:
                            item = (path, self.class_to_tgt_idx[tgt])
                        else:
                            item = (path, self.class_to_tgt_idx[self.val_img_to_class[fname]])
                        self.images.append(item)

    def return_label(self, idx):
        return [self.class_to_label[self.tgt_idx_to_class[i.item()]] for i in idx]

    def __len__(self):
        return self.len_dataset

    def __getitem__(self, idx):
        img_path, tgt = self.images[idx]
        with open(img_path, 'rb') as f:
            sample = Image.open(img_path)
            sample = sample.convert('RGB')
        if self.transform is not None:
            sample = self.transform(sample)

        return sample, tgt


def ensure_tinyimagenet(root='./data'):
    """Download and extract Tiny-ImageNet if it is not present."""
    target = os.path.join(root, 'tiny-imagenet-200', 'tiny-imagenet-200')
    if os.path.isdir(target):
        return target
    import urllib.request, zipfile
    base = os.path.join(root, 'tiny-imagenet-200')
    os.makedirs(base, exist_ok=True)
    zip_path = os.path.join(root, 'tiny-imagenet-200.zip')
    url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
    if not os.path.exists(zip_path):
        print('Downloading Tiny-ImageNet to', zip_path)
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(base)
    return target


def get_train(batchsize):
    dataset_dir = ensure_tinyimagenet('./data')
    # train_dir = os.path.join(dataset_dir, 'train')
    # val_dir = os.path.join(dataset_dir, 'val')

    test_dir = os.path.join(dataset_dir, 'test')
    # kwargs = {} if args.no_cuda else {'num_workers': 1, 'pin_memory': True}

    print('Preparing dataset ...')

    train_data = TinyImageNet(dataset_dir, train=True, transform=transform_train)
    val_data = TinyImageNet(dataset_dir, train=False, transform=transform_test)
    # train_data = datasets.ImageFolder(train_dir,
    #                                 transform=transform_train)
    #
    # val_data = datasets.ImageFolder(val_dir,
    #                                 transform=transform_test)

    print('Preparing data loaders ...')
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=batchsize,
                                              shuffle=True, num_workers=2)

    valloader = torch.utils.data.DataLoader(val_data, batch_size=1000,
                                            shuffle=False, num_workers=2)

    sup_trainloader = torch.utils.data.DataLoader(train_data, batch_size=256,
                                                  shuffle=True, num_workers=2)

    return trainloader, valloader, valloader, sup_trainloader



    




class Conv2d(nn.Module):
    """
    A custom 2D convolutional layer with optional normalization/standardization, activation, 
    and concatenation of input channels for self-contrastive inputs.

    Args:
        input_channels (int): Number of input channels.
        output_channels (int): Number of output channels.
        kernel_size (tuple or int): Size of the convolutional kernel.
        pad (int, optional): Padding size.
        batchnorm (bool, optional): Whether to apply batch normalization. Default is False.
        normdims (list, optional): Dimensions to apply normalization over. Default is [1,2,3].
        norm (str, optional): Normalization type, 'stdnorm' for standard normalization or 'L2norm'. Default is 'stdnorm'.
        bias (bool, optional): Whether to use bias in convolution. Default is True.
        dropout (float, optional): Dropout rate. Default is 0.0.
        padding_mode (str, optional): Padding mode for convolution (e.g., 'zeros', 'reflect'). Default is 'reflect'.
        concat (bool, optional): Whether to split input channels and apply convolution separately before summing. Default is True.
        act (str, optional): Activation function for transmitting information to the next layer not for plastisity, 'relu' or 'triangle'. Default is 'relu'.
    """
    def __init__(
        self, 
        input_channels, 
        output_channels, 
        kernel_size, 
        pad=0, 
        batchnorm=False, 
        normdims=[1,2,3], 
        norm="stdnorm",
        bias=True, 
        dropout=0.0, 
        padding_mode="reflect", 
        concat=True, 
        act="relu"
    ):
        super(Conv2d, self).__init__()

        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.normdims = normdims
        self.concat = concat  # 1 = feature-domain pairing layer, 0 = plain layer (set from --concats; not used inside forward)
        self.relu = torch.nn.ReLU()

        # Define convolutional layer
        # Weights for first layer: [output_channels, 32, 32, input_channels, kernel_size[0], kernel_size[1]]
        self.conv_layer = nn.Conv2d(
            in_channels=input_channels, 
            out_channels=output_channels, 
            kernel_size=kernel_size, 
            bias=bias
        )
        
        # Initialize weights using Xavier uniform initialization
        init.xavier_uniform_(self.conv_layer.weight)
        # Set padding parameters
        self.padding_mode = padding_mode
        self.F_padding = (pad, pad, pad, pad)  # Symmetric padding on all sides
        
        
        # Define activation function
        if act == 'relu':
            self.act = torch.nn.ReLU()
        else:
            self.act = triangle()
        
        # Apply batch normalization if enabled
        if batchnorm:
            self.bn1 = nn.BatchNorm2d(self.input_channels, affine=False)
        else:
            self.bn1 = nn.Identity()

        # Select normalization type (Standard Normalization or L2 Normalization)
        if norm == "L2norm":
            self.norm = L2norm(dims = normdims)
        elif norm == "stdnorm":
            self.norm = standardnorm(dims = normdims)
        else:
            self.norm = nn.Identity()

    def forward(self, x):
        """
        Forward pass of the convolutional layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            torch.Tensor: Output tensor after convolution without activation.
        """
        # batchnorm is false by default
        x = self.bn1(x)
        x = F.pad(x, self.F_padding, self.padding_mode)
        x = self.norm(x) #stardardization before convolutions

        out = self.conv_layer(x)

        return out

def train(nets, device, optimizers,schedulers, threshold1,threshold2,  dims_in, dims_out, epochs, pool
            , a,b, lamda, freezelayer,period,extra_pool, tr_and_eval, Layer_out, all,trainloader
            , valloader, testloader, suptrloader,pre_std, stdnorm_out, search, p
            , config, alleps, nan_flag = False):
    """
    Trains neural network layers in a greedy layer-wise manner (previous layers frozon).

    Args:
        nets (list): List of neural network layers.
        device (str): Device to run computations on ('cuda' or 'cpu').
        optimizers (list): List of optimizers for each layer.
        schedulers (list): Learning rate schedulers for each layer.
        threshold1 (list): List of Threshold values for Positive examples. 
        threshold2 (list): List of Threshold values for negative examples.
        dims_in (tuple): Dimensions for input normalization.
        dims_out (tuple): Dimensions for output normalization.
        epochs (int): Number of training epochs.
        pool (list): Pooling layers for each network layer.
        a (float): Scaling parameter for positive sample loss, default=1.
        b (float): Scaling parameter for negative sample loss, default=1.
        lamda (list): Regularization coefficients for each layer.
        freezelayer (int): Number of layers where weights were frozon.
        period (list): Number of batches before updating the learning rate.
        extra_pool (list): Extra pooling layers for feature retrieval.
        tr_and_eval (bool): Whether to evaluate the model during unsupervised SCSF training.
        Layer_out (list): Layers to use for final classifier.
        trainloader (DataLoader): Training dataset loader.
        valloader (DataLoader): Validation dataset loader.
        testloader (DataLoader): Test dataset loader.
        suptrloader (DataLoader): Supervised training dataset loader for evaluation.
        p (int): Number of negative samples per positive sample, default=1. 
        config (dict): Configuration dictionary.
        alleps (list): Epochs per layer.

    Returns:
        tuple: (nets, all_pos, all_neg, Dims, taccs) if `tr_and_eval` is True,
               else (nets, all_pos, all_neg, Dims).
    """
    all_pos = [];all_neg= []
    NL = len(nets)
    for i in range(NL):
        all_pos.append([])
        all_neg.append([])
        
    firstpass=True
    nbbatches = 0
    
    NBLEARNINGEPOCHS = epochs

    if epochs == 0:
        N_all = NBLEARNINGEPOCHS +1
    else:
        N_all = NBLEARNINGEPOCHS

    Dims = []
    taccs = []
    # Start the experiment !
    best_acc = 0

    for epoch in range(N_all):

        t_epoch_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print("Epoch", epoch)
        #correct=0; total=0
        if epoch < NBLEARNINGEPOCHS and epochs !=0:
            for i, net in enumerate(nets):
                net.train()
            
            # print("Unlabeled.")
            UNLAB = True
            zeloader = trainloader
        else: # epoch  < UNLABPERIOD + TRAINPERIOD:
            for net in nets:
                net.eval()
            if epoch == NBLEARNINGEPOCHS:
                # With frozen weights, acquire network responses to training set
                UNLAB = False; 
                zeloader = testloader
            else:
                raise(ValueError("Wrong epoch!")) 

        goodness_pos = 0
        goodness_neg = 0

        for numbatch, (x, _) in enumerate(zeloader):
            #print(numbatch)
            nbbatches += 1
            x = x.to(device)

            for i in range(NL):
                if nan_flag:
                    if tr_and_eval:
                        return nets, all_pos, all_neg, Dims, best_acc, nan_flag
                    else:
                        return nets, all_pos, all_neg, Dims, nan_flag
                if nets[i].concat:
                    # pairing layer: normalize each sample, run a single conv
                    # forward, then build pos/neg pairs in the feature domain
                    x = stdnorm(x, dims=dims_in)
                    x = nets[i](x)
                    x, x_neg = pair_batch(x, x, p=1)
                else:
                    x = nets[i](x)
                    x_neg = nets[i](x_neg)
                # [EQNORM] equalize the norms of the positive/negative features
                # entering the goodness (scaling factor detached; the lambda term
                # below still uses the raw goodness)
                npos = x.pow(2).sum(dim=[1, 2, 3], keepdim=True).clamp_min(1e-12).sqrt()
                nneg = x_neg.pow(2).sum(dim=[1, 2, 3], keepdim=True).clamp_min(1e-12).sqrt()
                nbar = 0.5 * (npos + nneg)
                r_pos = (nbar / npos).clamp(max=5.0)
                r_neg = (nbar / nneg).clamp(max=5.0)
                z_pos = x * r_pos.detach()
                z_neg = x_neg * r_neg.detach()
                yforgrad = nets[i].relu(z_pos).pow(2).mean([1])
                yforgrad_neg = nets[i].relu(z_neg).pow(2).mean([1])
                yforgrad_raw = nets[i].relu(x).pow(2).mean([1])
                if i < freezelayer:
                    UNLAB = False
                    
                else:
                    UNLAB = True

                if UNLAB and epoch<alleps[i]:
                    optimizers[i].zero_grad()
                    loss =  F.softplus(
                        a*(- yforgrad  + threshold1[i])).mean([1,2]).mean(
                        ) + F.softplus(
                            b*(yforgrad_neg  - threshold2[i])).mean([1,2]).mean() + lamda[i] * torch.norm(yforgrad_raw, p=2, dim = (1,2)).mean(
                            )
                    loss.backward()
                    optimizers[i].step()  
                    if torch.isnan(loss):
                        nan_flag = True
                        continue
                    if (nbbatches+1)%period[i] == 0:
                        schedulers[i].step()
                        print(f'nbbatches {nbbatches+1} learning rate: {schedulers[i].get_last_lr()[0]}')  
                
                x = pool[i](nets[i].act(x)).detach()
                x_neg = pool[i](nets[i].act(x_neg)).detach()

                if firstpass:
                    print("Layer", i, ": x.shape:", x.shape, "y.shape (after MaxP):", x.shape, end=" ")
                    _, channel, h, w = x.shape
                    Dims.append(channel * h * w)
                
            firstpass = False
            goodness_pos += (torch.mean(yforgrad.mean([1,2]))).item()
            goodness_neg += (torch.mean(yforgrad_neg.mean([1,2]))).item()

            if UNLAB and numbatch == len(zeloader) - 1:
                print(goodness_pos/len(zeloader), goodness_neg/len(zeloader))
                all_pos[i].append(goodness_pos)
                all_neg[i].append(goodness_neg)
                goodness_pos,  goodness_neg = 0,0            

        if tr_and_eval:
            if epoch>10 and (epoch+1)%1==0:
                _, tacc = evaluate_model(nets, pool, extra_pool, config, loaders, search, Dims)
                if tacc > best_acc:
                    best_acc = tacc

        peak_mib = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else float('nan')
        reserved_mib = torch.cuda.max_memory_reserved() / 1024 ** 2 if torch.cuda.is_available() else float('nan')
        print(f"[TIME] backbone epoch {epoch}: {time.time() - t_epoch_start:.1f}s, peak_alloc {peak_mib:.0f} MiB, peak_reserved {reserved_mib:.0f} MiB", flush=True)

    print("Training done..")
    
    if tr_and_eval:

        return nets, all_pos, all_neg, Dims, best_acc, nan_flag
    else:
        return nets, all_pos, all_neg, Dims, nan_flag




def calculate_output_length(dims, nets, extra_pool, Layer, all_neurons):
    lengths = 0
    if all_neurons:
        for i, length in enumerate(dims):
            if i in Layer:
                lengths += length
    else:
        for i, length in enumerate(dims):
            #print(length)
            if i in Layer:
                len_after_pool = math.ceil((math.sqrt(length / nets[i].output_channels) - extra_pool[i].kernel_size) / extra_pool[i].stride + 1)
                lengths += len_after_pool*len_after_pool * nets[i].output_channels

    return lengths

def build_classifier(lengths, config):
    classifier = nn.Sequential(
        nn.Dropout(config.out_dropout),
        nn.Linear(lengths, 200)  # Assuming output dimension of 10
    ).to(config.device)
    if torch.cuda.device_count() > 2:
        classifier = nn.DataParallel(classifier)
    return classifier

def train_readout(classifier, nets, pool, extra_pool, loader, criterion, optimizer, config, epoch):
    # Training loop implementation
    classifier.train()
    
    correct = 0
    total = 0

    for i, (x, labels) in enumerate(loader):
        
        x, labels = x.to(config.device), labels.to(config.device)

        outputs = []

        with torch.no_grad():
            for j, net in enumerate(nets):
                if net.concat:
                    x = stdnorm(x, dims=config.dims_in)
                    x = net(x)
                    x, _ = pair_batch(x, x, p=1)
                    x = pool[j](net.act(x))
                else:
                    x = pool[j](net.act(net(x)))

                if not config.all_neurons:
                    out = extra_pool[j](x)

                if config.stdnorm_out:
                    out = stdnorm(out, dims = config.dims_out)
                #out = out.flatten(start_dim=1)
                if j in config.Layer_out:
                    #outputs.append(out)
                    outputs.append(out.view(out.size(0), -1))

        outputs = torch.cat(outputs, dim = 1)    
        #print(outputs.shape)
        # zero the parameter gradients
        optimizer.zero_grad()
        # forward + backward + optimize
        #print(inputs.device, next(classifier.parameters()).device)
        outputs = classifier(outputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return correct / total

def accuracy(output, target, topk=(1,5)):
    """
    Computes the accuracy over the k top predictions for the specified values of k.
    
    Args:
    output: Model predictions (logits)
    target: True labels
    topk: Tuple of top-k values to calculate accuracy for
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # Get top-k predictions
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # Get top-k indices
        pred = pred.t()  # Transpose for comparison
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # Compare with ground truth

        accs = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            accs.append(correct_k.mul_(100.0 / batch_size))  # Convert to percentage

        return accs  # Returns a list of accuracies (top-1, top-5)


def test_readout(classifier, nets, pool, extra_pool, loader, criterion, config, epoch, mode):
    # Testing/evaluation loop implementation
    # on the test set
    classifier.eval()
    running_loss = 0.
    correct = 0
    total = 0
    # since we're not training, we don't need to calculate the gradients for our outputs
    #if search:
    top1_acc = 0
    top5_acc = 0
    with torch.no_grad():
        for i, (x, labels) in enumerate(loader):
            x, labels = x.to(config.device), labels.to(config.device)

            outputs = []
            for j, net in enumerate(nets):
                if net.concat:
                    x = stdnorm(x, dims=config.dims_in)
                    x = net(x)
                    x, _ = pair_batch(x, x, p=1)
                    x = pool[j](net.act(x))
                else:
                    x = pool[j](net.act(net(x)))

                if not config.all_neurons:
                    out = extra_pool[j](x)

                if config.stdnorm_out:
                    out = stdnorm(out, dims = config.dims_out)
                #out = out.flatten(start_dim=1)
                if j in config.Layer_out:
                    #outputs.append(out)
                    outputs.append(out.view(out.size(0), -1))

            outputs = torch.cat(outputs, dim = 1) 
            outputs = classifier(outputs)
            _, predicted = torch.max(outputs.data, 1)
    
            acc1, acc5 = accuracy(outputs, labels, topk=(1, 5))
            top1_acc += acc1.item() * labels.size(0)
            top5_acc += acc5.item() * labels.size(0)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()
            loss = criterion(outputs, labels)
            running_loss += loss.item()

    top1_acc /= total
    top5_acc /= total

    if mode == 'Val':
        print(f'Accuracy of the network on the 10000 '+ mode+ f' images: {100 * correct / total} %')
        print(f'[{epoch + 1}] loss: {running_loss / total:.3f}')
        print(f"Top-1 Accuracy: {top1_acc:.2f}%")
        print(f"Top-5 Accuracy: {top5_acc:.2f}%")

    return correct / total

def evaluate_model(nets, pool, extra_pool, config, loaders, search, Dims):
    """
    Evaluates a trained neural network model by training a classifier on top of extracted features.

    Args:
        nets (list): List of trained neural network layers.
        pool (list): List of pooling layers corresponding to each network layer.
        extra_pool (list): Additional pooling layers for feature extraction.
        config (EvaluationConfig): Configuration containing evaluation parameters.
        loaders (tuple): Tuple containing (trainloader, valloader, testloader, suptrloader).
        search (bool): If True, validation is done using the test dataset.
        Dims (list): Dimensions of each layer's output feature map, calculated from calculate_output_length

    Returns:
        tuple: (acc_train, acc_val) where:
            - acc_train (float): Final accuracy on the training dataset.
            - acc_val (float): Final accuracy on the validation dataset.
    """
    current_rng_state = torch.get_rng_state()
    torch.manual_seed(42)
    #Layer = config.Layer_out
    lengths = calculate_output_length(Dims, nets, extra_pool, config.Layer_out, config.all_neurons)
    print(lengths)
    classifier = build_classifier(lengths, config)
    
    _, valloader, testloader, suptrloader = loaders
    # Optimizer and criterion setup
    optimizer = optim.Adam(classifier.parameters(), lr=0.001)
    epochs = 100
    lr_scheduler = CustomStepLR(optimizer, nb_epochs=epochs)
    #lr_scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    if not search:
        valloader = testloader
    
    for j, net in enumerate(nets):
        net.eval()
    
    for epoch in range(epochs):
        acc_train = train_readout(classifier, nets, pool, extra_pool, suptrloader, criterion, optimizer, config, epoch)
        lr_scheduler.step()
        if epoch % 20 == 0 or epoch == (epochs-1):
            print(f'Accuracy of the network on the 100000 train images: {100 * acc_train} %')
            acc_train = test_readout(classifier, nets, pool, extra_pool, suptrloader, criterion, config,epoch, 'Train')
            acc_val = test_readout(classifier, nets, pool, extra_pool, valloader, criterion, config,epoch, 'Val')
    
    torch.set_rng_state(current_rng_state)

    return acc_train, acc_val 


def create_layer(layer_config,opt_config, load_params, device, act):
    layer_num = layer_config['num']-1

    net = Conv2d(layer_config["ch_in"], layer_config["channels"], (layer_config["kernel_size"], layer_config["kernel_size"]),
                  pad = layer_config["pad"], norm = "stdnorm", padding_mode = layer_config["padding_mode"], act = act)
    
    if load_params:
        net.load_state_dict(torch.load('./weights/SCSF_TinyImageNet_eqnorm_l' + str(layer_num) +'.pth', map_location='cpu'))
        for param in net.parameters():
            param.requires_grad = False

    if layer_config["pooltype"] == 'Avg':
        pool = nn.AvgPool2d(kernel_size=layer_config["pool_size"], stride=layer_config["stride_size"], padding=layer_config["padding"], ceil_mode=True)
    else:
        pool = nn.MaxPool2d(kernel_size=layer_config["pool_size"], stride=layer_config["stride_size"], padding=layer_config["padding"], ceil_mode=True)

    if layer_config["extra_pooltype"] == 'Avg':
        extra_pool = nn.AvgPool2d(kernel_size= layer_config["extra_pool_size"], stride=layer_config["extra_pool_size"], padding=0, ceil_mode=True)
    else:
        extra_pool = nn.MaxPool2d(kernel_size= layer_config["extra_pool_size"], stride=layer_config["extra_pool_size"], padding=0, ceil_mode=True)
        
    net.to(device)
    optimizer = AdamW(net.parameters(), lr=opt_config["lr"], weight_decay=opt_config["weight_decay"])
    scheduler = ExponentialLR(optimizer, opt_config["gamma"])

    return net, pool, extra_pool, optimizer, scheduler


def hypersearch(dims, dims_in, dims_out, Batchnorm, epochs
    , a, b, all_neurons, NL, Layer_out, tr_and_eval
    ,pre_std, stdnorm_out, search, device_num, loaders,p,seed_num
    ,lr,weight_decay,gamma,threshold1,threshold2,lamda,period,out_dropout,act, concats, alleps,freezelayer):
    """
    Conducts a unsupervised SCSF training followed by supervised evaluation of the trained networks.
    Args:
        dims (tuple): Input feature dimensions.
        dims_in (tuple): Input normalization dimensions.
        dims_out (tuple): Output normalization dimensions.
        Batchnorm (bool): Whether to use batch normalization.
        epochs (int): Number of epochs to train.
        a (float): Contrastive loss parameter.
        b (float): Contrastive loss parameter.
        all_neurons (bool): If True, uses all neurons.
        NL (int): Number of layers in the network.
        Layer_out (list): Indices of layers used for output.
        tr_and_eval (bool): If True, perform evaluation while training.
        pre_std (bool): If True, standardize inputs before training.
        stdnorm_out (bool): If True, standardize outputs.
        search (bool): If True, enables parameter search mode.
        device_num (int): GPU device number.
        loaders (tuple): Data loaders for training, validation, and testing.
        p (int): Number of negative samples per positive sample.
        seed_num (int): Random seed for reproducibility.
        lr (list): Learning rates for each layer.
        weight_decay (list): Weight decay values per layer.
        gamma (list): Learning rate decay factors.
        threshold1 (list): Positive sample contrastive thresholds.
        threshold2 (list): Negative sample contrastive thresholds.
        lamda (list): Regularization coefficients per layer.
        period (list): Scheduler update periods per layer.
        out_dropout (float): Dropout rate for output layers.
        act (list): Activation functions for each layer.
        concats (tuple): Whether layers should use concatenation.
        alleps (list): Number of epochs per layer.
        freezelayer (int): number of previous layers' weights to be frozon

    Returns:
        tuple: Accuracy, positive samples log, negative samples log, test outputs, trained networks.
    """
    trainloader, valloader, testloader, suptrloader = loaders
    torch.manual_seed(seed_num)
    
    device = 'cuda:' + str(device_num) if torch.cuda.is_available() else 'cpu'
    nets = []; optimizers = []; schedulers= []#; threshold1 = []; threshold2 = []; lamda = []; period= []
    trainouts = []; testouts = []; 
    pools = []; extra_pools = []

    config = load_config()

    #freezelayer = NL -3
    
    for i, (layer_config, opt_config) in enumerate(zip(config['IMAGENET']['layer_configs'][:NL], config['IMAGENET']['opt_configs'][:NL])):
        if i < freezelayer:
            load_params = True
        else:
            load_params = False
        #if i == NL-1:
        #load_params = False
        net, pool, extra_pool, _, _ = create_layer(layer_config, opt_config
                                                                   , load_params = load_params, device=device, act = act[i])
        nets.append(net)
        pools.append(pool)
        extra_pools.append(extra_pool)
        optimizer = AdamW(net.parameters(), lr=lr[i], weight_decay=weight_decay[i])
        optimizers.append(optimizer)
        schedulers.append(ExponentialLR(optimizer, gamma[i]))
         
    
    for (net, concat) in zip(nets, concats):
        net.concat = concat

    

    config = EvaluationConfig(device=device, dims=dims, dims_in=dims_in, dims_out=dims_out, stdnorm_out = stdnorm_out, 
                              out_dropout=out_dropout, Layer_out=Layer_out,pre_std = pre_std, all_neurons = all_neurons)
    tacc = 0


    if tr_and_eval:
        nets, all_pos, all_neg, _, tacc,nan_flag = train(
        nets, device, optimizers,schedulers, threshold1,threshold2, dims_in, dims_out, epochs, pools, a,b, lamda, freezelayer
        ,period, extra_pools, tr_and_eval, Layer_out, all_neurons,trainloader, valloader, testloader, suptrloader,pre_std, stdnorm_out
        ,search, p, config, alleps)

    else:
        nets, all_pos, all_neg, Dims, nan_flag = train(
        nets, device, optimizers,schedulers, threshold1,threshold2, dims_in, dims_out, epochs, pools, a,b, lamda, freezelayer
        ,period, extra_pools, tr_and_eval, Layer_out, all_neurons,trainloader, valloader, testloader, suptrloader,pre_std, stdnorm_out
        ,search, p, config, alleps)
        #torch.manual_seed(42)
        if NL == 2:
            return 0, all_pos, all_neg, nets
        if nan_flag:
            tacc = 0.1
        else:
            _, tacc = evaluate_model(nets, pools, extra_pools, config, loaders, search, Dims)
        #tacc = evaluation(trainouts, testouts, traintargets, testtargets, Layer_out)
        #tacc = evaluation_qudrant(trainouts, testouts, traintargets, testtargets, device, Layer_out)
    
    return tacc, all_pos, all_neg, nets


def main(device_num,tr_and_eval 
         ,save_model, loaders, NL, lr, weight_decay
         ,gamma, lamda, threshold1, threshold2
         ,act,concats,period, out_dropout,
         alleps, seed_num, freezelayer):
    """
    Main function to run training and evaluation.
    
    Args:
        device_num (int): GPU device index.
        tr_and_eval (bool): Whether to train and evaluate.
        save_model (bool): Whether to save the trained model.
        loaders (tuple): Data loaders for training and evaluation.
        NL (int): Number of layers.
        lr (list): Learning rates per layer.
        weight_decay (list): Weight decay values per layer.
        gamma (list): Learning rate decay factors.
        lamda (list): Regularization lambda per layer.
        threshold1 (list): SCSF loss threshold for positive samples.
        threshold2 (list): SCSF loss threshold for negative samples.
        act (list): Activation functions per layer.
        concats (tuple): Concatenation settings per layer.
        period (list): Scheduler update periods per layer.
        alleps (list): Epochs per layer.
        out_dropout: Dropout rate of the final linear classifier
        seed_num (int): Random seed.
        freezelayer (int): number of previous layers' weights to be frozon

    Returns:
        float: Final training accuracy.
    """
    if NL == 2:
        epochs = max(alleps[:2])
    else:
        epochs = max(alleps)
    tacc, all_pos, all_neg, nets = hypersearch(
        
        dims =  (1,2,3),
        dims_in = (1,2,3), 
        dims_out = (1,2,3),
        Batchnorm = False, 
        epochs = epochs,
        a = 1,
        b = 1,
        all_neurons = False,
        NL = NL,
        Layer_out = [1, 2, 3, 4],
        tr_and_eval = tr_and_eval,
        pre_std = True,
        stdnorm_out = True,
        search = False,
        device_num = device_num,
        loaders = loaders,
        p = 1, 
        seed_num = seed_num,
        lr = lr,
        weight_decay = weight_decay,
        gamma = gamma,
        threshold1 = threshold1,
        threshold2 = threshold2,
        lamda = lamda,
        period = period,
        out_dropout = out_dropout,
        act = act,
        concats = concats,
        alleps = alleps,
        freezelayer = freezelayer,
    )

    # Save trained model if required
    if save_model:
        for i, net in enumerate(nets):
            torch.save(net.state_dict(), f'./weights/SCSF_TinyImageNet_eqnorm_l{i}.pth')
    return tacc


def get_arguments():
    """Parses command-line arguments for training configuration."""
    parser = argparse.ArgumentParser(description="Contrastive Forward-Forward Training Script", add_help=False)

    parser.add_argument("--lr", nargs='+', type=float, default=[0.011, 0.001, 0.00175, 0.0002, 0.0003], help="Learning rate per layer")
    parser.add_argument("--gamma", nargs='+', type=float, default=[0.99, 0.8, 1, 0.99, 1], help="LR decay rate per layer")
    parser.add_argument("--period", nargs='+', type=int, default=[500, 500, 500, 500, 500], help="LR decay rate period")
    parser.add_argument("--weight_decay", nargs='+', type=float, default=[0, 0, 0, 0.001, 0.0001], help="Weight decay")
    parser.add_argument("--lamda", nargs='+', type=float, default=[0, 0, 0, 0, 0], help="Regularization lambda")
    
    # Threshold values for contrastive loss
    parser.add_argument("--th1", nargs='+', type=float, default=[0.0, 3.18, 6.54, 5.18, 2.65], help="Positive sample thresholds")
    parser.add_argument("--th2", nargs='+', type=float, default=[2.26, 3.80, 6.55, 8.78, 8.02], help="Negative sample thresholds")
    parser.add_argument("--calib_json", type=str, default=None, help="Optional calibration JSON with th1_eq/th2_eq per layer")

    # Model structure and training
    parser.add_argument("--NL", type=int, default=5, help="Number of layers")
    parser.add_argument("--concats", nargs='+', type=int, default=[1, 0, 0, 0, 1], help="Pairing-layer mask per layer (1 = feature-domain pairing, 0 = plain)")
    parser.add_argument("--act", nargs='+', type=str, default=["triangle", "triangle", "triangle", "triangle", "relu"], help="Activation per layer")
    parser.add_argument("--alleps", nargs='+', type=int, default=[9, 13, 16, 19, 25], help="Epochs per layer")
    parser.add_argument("--out_dropout", type=float, default=0.3, help="Dropout rate of the final linear classifier")
    parser.add_argument("--freezelayer", type=int, default=None, help="number of previous layers' weights to be frozen (default: 0 for NL=2 phase A, 2 for NL=5 phase B)")
    
    # Device settings
    parser.add_argument("--device_num", type=int, default=0, help="GPU device to use for training/testing")
    parser.add_argument("--seed_num", type=int, default=1234, help="Random seed for reproducibility")
    
    # Training options
    parser.add_argument("--tr_and_eval", action="store_true", help="Enable training with evaluation")
    parser.add_argument("--save_model", action="store_true", default=True, help="Save trained model")
    
    return parser


if __name__ == "__main__":
    args = get_arguments().parse_args()
    if args.freezelayer is None:
        args.freezelayer = 0 if args.NL == 2 else 2
    if args.calib_json is not None:
        with open(args.calib_json, encoding="utf-8") as _f:
            _calib = json.load(_f)
        _layers = _calib["layers"]
        args.th1 = [float(_l["th1_eq"]) for _l in _layers]
        args.th2 = [float(_l["th2_eq"]) for _l in _layers]
    print("Running with arguments:")
    for arg in vars(args):
        print(f"{arg} = {getattr(args, arg)}")

    # Load data
    loaders = get_train(batchsize=200)
    # Run training
    tsacc = main(
        device_num=args.device_num,
        tr_and_eval=args.tr_and_eval,
        save_model=args.save_model,
        loaders=loaders,
        NL=args.NL,
        lr=args.lr,
        weight_decay=args.weight_decay,
        gamma=args.gamma,
        lamda=args.lamda,
        threshold1=args.th1,
        threshold2=args.th2,
        act=args.act,
        concats=args.concats,
        period= args.period,
        out_dropout=args.out_dropout,
        alleps=args.alleps,
        seed_num=args.seed_num,
        freezelayer=args.freezelayer,
    )

    