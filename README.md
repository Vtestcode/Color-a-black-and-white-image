Image Colorization using OpenCV DNN

This project uses a deep neural network (DNN) model from Caffe to automatically convert grayscale images into colorized images. The model predicts the a and b color channels in the Lab color space using a trained neural network and combines them with the original L channel to generate a color image.

The implementation is built with Python, OpenCV, and NumPy, and demonstrates how pre-trained deep learning models can be integrated with OpenCV's DNN module.

Project Overview

Traditional grayscale images only contain intensity information. This project applies a pre-trained deep learning colorization model that predicts missing color components.

Workflow:

Load the pretrained Caffe model

Convert the input image from BGR → LAB color space

Extract the L (lightness) channel

Feed the L channel into the neural network

Predict a and b color channels

Combine L + predicted ab channels

Convert back to BGR color space

Display the original and colorized images side-by-side

How to Run

Run the script:

python main.py

The program will:

Load the grayscale image

Apply deep learning colorization

Display the original and colorized images side-by-side

Output window example:

Grayscale -> Colour

Left side → Original image
Right side → Colorized image