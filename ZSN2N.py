import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
import os
import sys
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define network
class Network(nn.Module):
    def __init__(self, n_chan, chan_embed=48):
        super(Network, self).__init__()
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.conv1 = nn.Conv2d(n_chan, chan_embed, 3, padding=1)
        self.conv2 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
        self.conv3 = nn.Conv2d(chan_embed, n_chan, 1)
    
    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.conv3(x)
        return x

# Downsampling function
def pair_downsampler(img):
    c = img.shape[1]
    filter1 = torch.FloatTensor([[[[0, 0.5], [0.5, 0]]]]).to(img.device).repeat(c, 1, 1, 1)
    filter2 = torch.FloatTensor([[[[0.5, 0], [0, 0.5]]]]).to(img.device).repeat(c, 1, 1, 1)
    output1 = F.conv2d(img, filter1, stride=2, groups=c)
    output2 = F.conv2d(img, filter2, stride=2, groups=c)
    return output1, output2

# Loss function
def mse(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    return nn.MSELoss()(gt, pred)

def loss_func(model, noisy_img):
    noisy1, noisy2 = pair_downsampler(noisy_img)
    pred1, pred2 = noisy1 - model(noisy1), noisy2 - model(noisy2)
    loss_res = 0.5 * (mse(noisy1, pred2) + mse(noisy2, pred1))
    noisy_denoised = noisy_img - model(noisy_img)
    denoised1, denoised2 = pair_downsampler(noisy_denoised)
    loss_cons = 0.5 * (mse(pred1, denoised1) + mse(pred2, denoised2))
    return loss_res + loss_cons

# Training function
def train(model, optimizer, noisy_img):
    model.train()
    loss = loss_func(model, noisy_img)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

# Denoising function
def denoise(model, noisy_img):
    model.eval()
    with torch.no_grad():
        return torch.clamp(noisy_img - model(noisy_img), 0, 1)

# Initialize model
model = Network(n_chan=1).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)

folder = sys.argv[1]+'/'
outdir = sys.argv[2]+'/'
Path(outdir).mkdir(exist_ok=True)
    
# Training loop
for file in os.listdir(folder):    
    img = np.load(folder+file)
    minner = np.amin(img)
    img = img-minner
    maxer = np.amax(img)
    img = img/maxer
    
    noisy_img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # Normalize
    noisy_img = noisy_img.to(device)
    
    max_epoch = 2000
    for epoch in tqdm(range(max_epoch)):
        train(model, optimizer, noisy_img)
        scheduler.step()
    
    denoised_img = denoise(model, noisy_img).squeeze()*maxer+minner
    
    # Save model
    #torch.save(model.state_dict(), "./model.pth")
    np.save(outdir+file,denoised_img.cpu().numpy())
