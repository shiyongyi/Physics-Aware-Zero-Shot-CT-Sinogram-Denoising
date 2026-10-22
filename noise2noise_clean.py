import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import sys
# ------------------------- Model -------------------------

# -------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=0)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=0)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        # Reflect pad before convolution
        x_pad = F.pad(x, (1, 1, 1, 1), mode='reflect')  # (left, right, top, bottom)
        out = self.act(self.conv1(x_pad))

        out = F.pad(out, (1, 1, 1, 1), mode='reflect')
        out = self.conv2(out)

        return x + out  # Residual connection

class Net(nn.Module):
    def __init__(self, n_chan=1, chan_embed=48):
        super().__init__()
        self.head_conv = nn.Conv2d(n_chan, chan_embed, 3, padding=0)
        self.body = nn.Sequential(                  
            ResidualBlock(chan_embed),
            ResidualBlock(chan_embed)
        )
        self.tail_conv = nn.Conv2d(chan_embed, n_chan, 1)

    def forward(self, x):
        # Pad input before head      
        x_pad = F.pad(x, (1, 1, 1, 1), mode='reflect')
        x = F.leaky_relu(self.head_conv(x_pad), 0.2)

        x = self.body(x)

        x = self.tail_conv(x)
        return x
    
def psnr_numpy(img, ref, data_range=None):
    """
    Peak Signal-to-Noise Ratio.
    img  : denoised / reconstructed image  (H×W or N×C×H×W array)
    ref  : reference (ground-truth) image  (same shape as img)
    data_range : maximum possible pixel value minus the minimum one.
                 If None, it is inferred from ref.
    Returns
    -------
    psnr : float  (dB)
    """
    img = np.asarray(img, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    mse = np.mean((img - ref) ** 2)
    if mse == 0:
        return float("inf")

    if data_range is None:
        data_range = ref.max() - ref.min()   # e.g. 1.0 for [0,1]

    return 20 * np.log10(data_range) - 10 * np.log10(mse)
              
# ------------------------- Loss Functions -------------------------

def total_loss(output, target,epsilon=1e-3):
    y_raw = torch.exp(target/10).clamp(min=1e-6)
    weight =  y_raw
    loss = torch.mean(weight*(output-target)**2)  
   
    #return F.mse_loss(output, target)
    return loss 


# ------------------------- Train -------------------------
def train_test(folder, reffolder, outfolder, num_epochs):   
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    file_list = [f for f in os.listdir(folder) if f.endswith('.npy')]
          
    for file_name in tqdm(file_list):
        file_path = os.path.join(folder,file_name)
        ref_file_path = os.path.join(reffolder,file_name)
        
        sino = np.load(file_path).astype(np.float32)        
        max_val = sino.max()
        sino = sino/max_val
        sino = torch.from_numpy(sino).unsqueeze(0).to(device)
        
        label = np.load(ref_file_path).astype(np.float32)     
        label = label/max_val
        label = torch.from_numpy(label).unsqueeze(0).to(device)
        
        model = Net().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
    
        for epoch in range(num_epochs):
            model.train()
            outputs = model(sino)
            loss = total_loss(outputs, label)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            model.eval()
            with torch.no_grad():        
                preds = model(sino).cpu().squeeze(1).numpy() 
                
                final = np.mean(preds, axis=0)        
                
                restored = final * max_val
                
                print(f"Epoch {epoch}")
        np.save(os.path.join(outfolder, file_name), restored)

# ------------------------- Run -------------------------
if __name__ == "__main__":
    folder = sys.argv[1]+'/'
    reffolder = sys.argv[2]+'/'
    outfolder = sys.argv[3]+'/'
    Path(outfolder).mkdir(exist_ok=True)
    
    # Train and test
    train_test(folder, reffolder, outfolder, num_epochs=2000)