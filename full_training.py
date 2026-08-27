import torch
import numpy as np

from scipy.ndimage import distance_transform_edt
from pathlib import Path
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader

from network_tools import get_masks
from network_tools import scale_tensor
from network_film import MS_Net_FiLM
from network import MS_Net

def preprocess_data(data, num_scales=2):
  """
  Transforms array to different scales as tensors and returns them as list. 
  """
  # Convert data into torch tensor
  data = torch.as_tensor(data, dtype=torch.float32)

  # Add dimensions to torch tensor
  data = data[None, None, :, :, :]

  # Compute data on different scales
  ds_data = []
  ds_data.append(data)
  for i in range( num_scales-1 ):
    ds_data.append( scale_tensor( ds_data[-1], scale_factor=1/2, mode='nearest') )

  data = ds_data[::-1] # Returns the reversed list (smallest images first)

  return data

def calc_loss(y_pred, y, loss_f, log):

    loss = 0
    y_var = y[-1].var()
    for scale, [y_hat,yi] in enumerate(zip(y_pred, y)):
        loss_scale = loss_f(y_hat,yi)#/y_var
        loss += loss_scale
        prefix = f'scale_{scale}_'
        log[prefix + 'loss'] =  loss_scale.item()

    log['loss'] = loss.item()

    return loss, log

class PorousMediaDatasetScalar(Dataset):
    """
    Images and simulations in root_dir.
    In init step for all images the euclidiean distance is calculated.
    Those and their corresponding simulations are preprocessed (scaled).
    Tasks are calculated and everything is loaded to RAM. 
    """
    def __init__(self, 
                 root_dir: str, 
                 scales: int, 
                 scalar_values: torch.Tensor,
                 transform=None, 
                 input_channel=[0, 1, 2, 3, 4, 5], 
                 mask_channel=4, 
                 simulation_channel=0):
        self.root_dir = Path(root_dir)
        self.scales = scales
        self.transform = transform

        self.image_paths = []
        self.sim_image_paths = []
        self.edist_scales = []
        self.masks = []
        self.sim_scales = []

        for dir_path in sorted(self.root_dir.glob("*.pt")):
            self.image_paths.append(str(dir_path))

                
        temp_images = []
        temp_edist = []
        temp_masks = []
        temp_sims = []

        for img_path in self.image_paths:
            tensor = torch.load(img_path, map_location="cpu").float()
            image = tensor[input_channel]
            mask_source = tensor[mask_channel]
            simulation = tensor[simulation_channel]
            edist = distance_transform_edt(mask_source.numpy() > 0)
            edist = edist / np.amax(edist) if np.amax(edist) > 0 else edist
            edist_scale = preprocess_data(edist, self.scales)
            sim_scale = preprocess_data(simulation, self.scales)
            masks = get_masks(edist_scale[-1], self.scales)

            temp_images.append(torch.tensor(image, dtype=torch.float32))
            temp_edist.append([e.detach().clone() for e in edist_scale])
            temp_masks.append([m.detach().clone() for m in masks])
            temp_sims.append([s.detach().clone() for s in sim_scale])

        self.images = torch.stack(temp_images)
        num_scales = len(temp_masks[0])
        self.edist_scales = [
            torch.stack([sample[s] for sample in temp_edist]) for s in range(num_scales)
        ]
        self.masks = [
            torch.stack([sample[s] for sample in temp_masks]) for s in range(num_scales)
        ]
        self.sim_scales = [
            torch.stack([sample[s] for sample in temp_sims]) for s in range(num_scales)
        ]
        self.scalar_inputs = scalar_values

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = self.images[idx]
        edist_sample = [scale[idx] for scale in self.edist_scales]
        mask_sample = [scale[idx] for scale in self.masks]
        simulation = [scale[idx] for scale in self.sim_scales]
        scalar_input = self.scalar_inputs[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, edist_sample, mask_sample, simulation, scalar_input

class PorousMediaDataset(Dataset):
    """
    Images and simulations in root_dir.
    In init step for all images the euclidiean distance is calculated.
    Those and their corresponding simulations are preprocessed (scaled).
    Tasks are calculated and everything is loaded to RAM. 
    """
    def __init__(self, root_dir: str, scales: int, transform=None, input_channel=[0, 1, 2, 3, 4, 5], mask_channel=4, simulation_channel=0):
        self.root_dir = Path(root_dir)
        self.scales = scales
        self.transform = transform

        self.image_paths = []
        self.sim_image_paths = []
        self.edist_scales = []
        self.masks = []
        self.sim_scales = []

        for dir_path in sorted(self.root_dir.glob("*.pt")):
            self.image_paths.append(str(dir_path))

                
        temp_images = []
        temp_edist = []
        temp_masks = []
        temp_sims = []

        for img_path in self.image_paths:
            tensor = torch.load(img_path, map_location="cpu").float()
            image = tensor[input_channel]
            mask_source = tensor[mask_channel]
            simulation = tensor[simulation_channel]
            edist = distance_transform_edt(mask_source.numpy() > 0)
            edist = edist / np.amax(edist) if np.amax(edist) > 0 else edist
            edist_scale = preprocess_data(edist, self.scales)
            sim_scale = preprocess_data(simulation, self.scales)
            masks = get_masks(edist_scale[-1], self.scales)

            temp_images.append(torch.tensor(image, dtype=torch.float32))
            temp_edist.append([e.detach().clone() for e in edist_scale])
            temp_masks.append([m.detach().clone() for m in masks])
            temp_sims.append([s.detach().clone() for s in sim_scale])

        self.images = torch.stack(temp_images)
        num_scales = len(temp_masks[0])
        self.edist_scales = [
            torch.stack([sample[s] for sample in temp_edist]) for s in range(num_scales)
        ]
        self.masks = [
            torch.stack([sample[s] for sample in temp_masks]) for s in range(num_scales)
        ]
        self.sim_scales = [
            torch.stack([sample[s] for sample in temp_sims]) for s in range(num_scales)
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = self.images[idx]
        edist_sample = [scale[idx] for scale in self.edist_scales]
        mask_sample = [scale[idx] for scale in self.masks]
        simulation = [scale[idx] for scale in self.sim_scales]

        if self.transform is not None:
            image = self.transform(image)

        return image, edist_sample, mask_sample, simulation

def train_film(model: MS_Net_FiLM,
          train_dataloader, val_dataloader,
          optimizer, scheduler, num_epochs, loss_function, accumulation_steps):
    """
    Training of MS_Net with mini batch gradient descent. 
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    model = model.to(device)

    loss_logs = []
    val_loss_logs = []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()

        for batch_idx, (_, image_scales, masks, simulation, scalar) in enumerate(train_dataloader):

            x_sample = [scale.squeeze(0).to(device) for scale in image_scales]
            mask_sample = [scale.squeeze(0).to(device) for scale in masks]
            y_sample = [scale.squeeze(0).to(device) for scale in simulation]

            y_hat = model(x_sample, mask_sample, scalar)

            batch_loss, _ = calc_loss(y_hat, y_sample, loss_function, {})
            batch_loss.backward()
            
            epoch_loss += batch_loss.item()            

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_dataloader):
                optimizer.step()
                optimizer.zero_grad()

            print(f'Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{len(train_dataloader)} | Loss: {batch_loss.item()}')

        scheduler.step(epoch_loss)

        if epoch % 100 == 0:
            loss_logs.append(epoch_loss)

            model.eval()
            val_loss = 0

            with torch.no_grad():
                for batch_idx, (_, image_scales, masks, simulation, scalar) in enumerate(val_dataloader):
                    x_sample = [scale.squeeze(0).to(device) for scale in image_scales]
                    mask_sample = [scale.squeeze(0).to(device) for scale in masks]
                    y_sample = [scale.squeeze(0).to(device) for scale in simulation]

                    y_hat = model(x_sample, mask_sample, scalar)
                    loss, _ = calc_loss(y_hat, y_sample, loss_function, {})
                    val_loss += loss.item()

            arg_val_loss = val_loss / len(val_dataloader)
            val_loss_logs.append(arg_val_loss)
            print(f'Epoch {epoch + 1}/{epochs} | Val Loss: {arg_val_loss}')

    torch.save(model.state_dict(), 'savedModels/model_weights.pth')
    return loss_logs, val_loss_logs

def train(model: MS_Net,
          train_dataloader, val_dataloader,
          optimizer, scheduler, num_epochs, loss_function, accumulation_steps):
    """
    Training of MS_Net with mini batch gradient descent. 
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    model = model.to(device)

    loss_logs = []
    val_loss_logs = []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()

        for batch_idx, (_, image_scales, masks, simulation) in enumerate(train_dataloader):

            x_sample = [scale.squeeze(0).to(device) for scale in image_scales]
            mask_sample = [scale.squeeze(0).to(device) for scale in masks]
            y_sample = [scale.squeeze(0).to(device) for scale in simulation]

            y_hat = model(x_sample, mask_sample)

            batch_loss, _ = calc_loss(y_hat, y_sample, loss_function, {})
            batch_loss.backward()
            
            epoch_loss += batch_loss.item()            

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_dataloader):
                optimizer.step()
                optimizer.zero_grad()

            print(f'Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{len(train_dataloader)} | Loss: {batch_loss.item()}')

        scheduler.step(epoch_loss)

        if epoch % 100 == 0:
            loss_logs.append(epoch_loss)

            model.eval()
            val_loss = 0

            with torch.no_grad():
                for batch_idx, (_, image_scales, masks, simulation) in enumerate(val_dataloader):
                    x_sample = [scale.squeeze(0).to(device) for scale in image_scales]
                    mask_sample = [scale.squeeze(0).to(device) for scale in masks]
                    y_sample = [scale.squeeze(0).to(device) for scale in simulation]

                    y_hat = model(x_sample, mask_sample)
                    loss, _ = calc_loss(y_hat, y_sample, loss_function, {})
                    val_loss += loss.item()

            arg_val_loss = val_loss / len(val_dataloader)
            val_loss_logs.append(arg_val_loss)
            print(f'Epoch {epoch + 1}/{epochs} | Val Loss: {arg_val_loss}')

    torch.save(model.state_dict(), 'savedModels/model_weights.pth')
    return loss_logs, val_loss_logs

if __name__ == '__main__':
    net = MS_Net_FiLM(
                num_scales   := 4,   # num of trainable convNets
                num_features  = 1,   # input features (Euclidean distance, etc)
                num_filters   = 2,   # num of kernels on each layer of the finest model (most expensive)
                summary       = False # print the model summary
    )
    input_channel = [0, 1, 2, 3, 4]
    target_channel = 0               
    mask_channel = 4 
    scalar_values = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float32)

    data = PorousMediaDatasetScalar("share", num_scales, scalar_values, input_channel=input_channel, mask_channel=mask_channel, simulation_channel=target_channel)
    # train_data, test_data = torch.utils.data.random_split(data, [0.8, 0,2])

    train_loader = DataLoader(data, batch_size=1, shuffle=False)
    test_loader = DataLoader(data, batch_size=1, shuffle=False)

    learning_rate = 1e-4
    epochs = 2500
    effective_batch_size = 4
    optimizer = Adam(net.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, threshold=1e-6, min_lr=1e-6, patience=25)
    loss_f = nn.MSELoss()
    loss_logs, val_logs = train_film(net, train_loader, test_loader, optimizer, scheduler, epochs, loss_f, effective_batch_size)