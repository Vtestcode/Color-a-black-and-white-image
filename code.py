import numpy as np 
import cv2
from cv2 import dnn
from pathlib import Path

#--------Model file paths--------#
BASE_DIR = Path(__file__).resolve().parent
proto_file = BASE_DIR / "Model" / "colorization_deploy_v2.prototxt"
model_file = BASE_DIR / "Model" / "colorization_release_v2.caffemodel"
hull_pts = BASE_DIR / "Model" / "pts_in_hull.npy"
img_candidates = [
    BASE_DIR / "image1.jpg",
    BASE_DIR / "images" / "img1.jpg",
]
img_path = next((p for p in img_candidates if p.exists()), img_candidates[0])
#--------------#--------------#

required_files = [proto_file, model_file, hull_pts, img_path]
missing_files = [str(path) for path in required_files if not path.exists()]
if missing_files:
    raise FileNotFoundError(
        "Missing required files:\n- " + "\n- ".join(missing_files)
    )

#--------Reading the model params--------#
net = dnn.readNetFromCaffe(str(proto_file), str(model_file))
kernel = np.load(str(hull_pts))
#-----------------------------------#---------------------#

#-----Reading and preprocessing image--------#
img = cv2.imread(str(img_path))
scaled = img.astype("float32") / 255.0
lab_img = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
#-----------------------------------#---------------------#

# add the cluster centers as 1x1 convolutions to the model
class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = kernel.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
#-----------------------------------#---------------------#

# we'll resize the image for the network
resized = cv2.resize(lab_img, (224, 224))
# split the L channel
L = cv2.split(resized)[0]
# mean subtraction
L -= 50
#-----------------------------------#---------------------#

# predicting the ab channels from the input L channel

net.setInput(cv2.dnn.blobFromImage(L))
ab_channel = net.forward()[0, :, :, :].transpose((1, 2, 0))
# resize the predicted 'ab' volume to the same dimensions as our
# input image
ab_channel = cv2.resize(ab_channel, (img.shape[1], img.shape[0]))


# Take the L channel from the image
L = cv2.split(lab_img)[0]
# Join the L channel with predicted ab channel
colorized = np.concatenate((L[:, :, np.newaxis], ab_channel), axis=2)

# Then convert the image from Lab to BGR 
colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
colorized = np.clip(colorized, 0, 1)

# change the image to 0-255 range and convert it from float32 to int
colorized = (255 * colorized).astype("uint8")

# Let's resize the images and show them together
img = cv2.resize(img,(640,640))
colorized = cv2.resize(colorized,(640,640))

result = cv2.hconcat([img,colorized])

cv2.imshow("Grayscale -> Colour", result)

cv2.waitKey(0)
