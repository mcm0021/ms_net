import numpy as np
import torch
import torch.nn as nn

from network_tools import scale_tensor

"""
The MS-Net 
A Computationally Efficient Multiscale Neural Network 


The code to generate each individual conv model was modified from:
https://github.com/tamarott/SinGAN

"""

class FiLMGenerator(nn.Module):
    num_beta_gamma = 2

    def __init__(self, film_input_dim, num_params_to_film, hidden_layers):
        super(FiLMGenerator, self).__init__()
        self.film_input_dim = film_input_dim
        self.num_params_to_film = num_params_to_film
        self.film_output_dim = self.num_beta_gamma * num_params_to_film

        self.mlp = nn.Sequential()
        layer_sizes = [self.film_input_dim] + hidden_layers + [self.film_output_dim]
        for i in range(len(layer_sizes) - 1): 
            self.mlp.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2: 
                self.mlp.append(nn.ReLU())

    def forward(self, x):

        film_output = self.mlp(x)
        # Split the output into beta and gamma
        beta, delta_gamma = torch.chunk(film_output, chunks=self.num_beta_gamma)
        gamma = delta_gamma + 1

        return beta, gamma

#TODO pass gamma and beta through those networks 

def get_trainable_models(scales, features, filters, f_mult):
    
    """
    Returns an array with n-trainable models (ConvNets)
    """
    
    models   = []         # empty list to store the models
    nc_in    = features   # number of inputs on the first layer
    norm     = True       # use Norm
    last_act = None       # activation function
    
    # list of number filters in each model (scale)
    num_filters = [ filters*f_mult**scale for scale in range(scales) ][::-1]
    print(f'Filters per model: {num_filters}')
   
    for it in range( scales ): # creates a model for each scale
        if it==1: nc_in+=1     # adds an additional input to the subsecuent models 
                               # to convolve the domain + previous(upscaled) result 
        models.append( get_model( nc_in    = nc_in,
                                  ncf      = num_filters[it],
                                  norm     = norm,
                                  last_act = last_act) )
    return models  


class get_model(nn.Module):
    def __init__(self, nc_in, ncf, norm, last_act):
        super(get_model, self).__init__()
        
        # default parameters
        nc_out     = 1   # number of output channels of the last layer
        ker_size   = 3   # kernel side-lenght
        padd_size  = 1   # padding size
        ncf_min    = ncf # min number of convolutional filters
        num_layers = 5   # number of conv layers
        
        # first block
        self.head = ConvBlock3D( in_channel  = nc_in,
                                 out_channel = ncf,
                                 ker_size    = ker_size,
                                 padd        = padd_size,
                                 stride      = 1,
                                 norm        = norm )
        
        # body of the model
        self.body = nn.Sequential()
        for i in range( num_layers-1 ):
            new_ncf = int( ncf/2**(i+1) )
            if i==num_layers-2: norm=False  # no norm in the penultimate block
          
            convblock = ConvBlock3D( in_channel  = max(2*new_ncf,ncf_min),
                                     out_channel = max(new_ncf,ncf_min),
                                     ker_size    = ker_size,
                                     padd        = padd_size,
                                     stride      = 1,
                                     norm        = norm)
            
            self.body.add_module( f'block{i+1}', convblock )
        
        if last_act == 'CELU':
            self.tail = nn.Sequential(
                                    nn.Conv3d( max(new_ncf,ncf_min), nc_out,
                                               kernel_size=1,stride=1, padding=0),
                                    nn.CELU()
                                 )
        else:
            self.tail = nn.Sequential(
                            nn.Conv3d( max(new_ncf,ncf_min), nc_out, kernel_size=1,
                                       stride=1, padding=0)) # no pad needed since 1x1x1
            
    def forward(self,x, beta = None, gamma = None):
        x = self.head(x, beta, gamma)
        # Apply FiLM parameters to each ConvBlock3D in the body
        for module in self.body:
            x = module(x, beta, gamma)
        x = self.tail(x)
        return x



class ConvBlock3D( nn.Module ):
    def __init__(self, in_channel, out_channel, ker_size, padd, stride, norm):
        super(ConvBlock3D,self).__init__()
        self.conv = nn.Conv3d( in_channel, 
                                    out_channel,
                                    kernel_size=ker_size,
                                    stride=stride,
                                    padding=padd ) 
        self.use_norm = norm
        if norm == True:
            self.i_norm = nn.InstanceNorm3d( out_channel )
        self.celu = nn.CELU( inplace=False ) 



    #TODO forward function with gamma and beta

    def forward(self, x, beta = None, gamma = None):
        """
        x: Tensor(in_channel, first_dim, second_dim, third_dim)
        beta: Tensor(out_channel)
        gamma: Tensor(out_channel)
        """
        x = self.conv(x)
        if self.use_norm:
            x = self.i_norm(x)

        if gamma is not None and beta is not None:
            # Keep FiLM parameters aligned with feature map device/dtype.
            gamma = gamma.to(device=x.device, dtype=x.dtype)
            beta = beta.to(device=x.device, dtype=x.dtype)
            # Reshape gamma and beta to match the dimensions of the feature map meaning they are broadcastable to the feature map dimensions, 
            # which is (out_channels, depth, height, width).
            gamma = gamma.view(-1, 1, 1, 1) 
            beta = beta.view(-1, 1, 1, 1)

            x = x * gamma + beta


        return self.celu(x)

class MS_Net_FiLM(nn.Module):
    
    def __init__(
                 self, 
                 net_name     = 'test1', 
                 num_scales   =  4,
                 num_features =  1, 
                 num_filters  =  2, 
                 f_mult       =  4,  
                 device       =  'cpu',
                 scalar_size   =  1,
                 summary      = False
                 ):
        
        super(MS_Net_FiLM, self).__init__()

        
        self.net_name = net_name
        self.scales   = num_scales
        self.feats    = num_features
        self.feats    = num_features
        self.device   = device

        num_params_to_film = 0; 
        for scale in range(self.scales): 
            num_params_to_film += 5 * num_filters * f_mult**scale
        
        self.film_generator = FiLMGenerator(scalar_size, num_params_to_film, [32])
        self.models   = nn.ModuleList( 
                                get_trainable_models( num_scales,
                                                      num_features,
                                                      num_filters,
                                                      f_mult ) )
        if summary:
            print(f'\n Here is a summary of your MS-Net ({net_name}): \n {self.models}')
        
        
        
        
    def forward(self, x_list, masks, scalar_vec):

        assert x_list[0].shape[1] == self.feats, \
        f'The number of features provided {x_list[0].shape[1]} \
            does not match with the input size {self.feats}'

        #TODO pass gamma and beta to each module 
        # Done 

        device = x_list[0].device
        self.film_generator = self.film_generator.to(device)
        scalar_tensor = torch.as_tensor(scalar_vec, dtype=torch.float32, device=device)
        beta, gamma = self.film_generator(scalar_tensor)

        # Carry-out the first prediction (pass through the coarsest model)
        current_beta = beta[:self.models[0].head.conv.out_channels]
        current_gamma = gamma[:self.models[0].head.conv.out_channels]
        y = [ self.models[0]( x_list[0], current_beta, current_gamma ) ]
        for scale,[ model,x ] in enumerate(zip( self.models[1:],x_list[1:] )):
            current_beta = beta[:model.head.conv.out_channels]
            current_gamma = gamma[:model.head.conv.out_channels]
            y_up = scale_tensor( y[scale], scale_factor=2 )*masks[scale]
            y.append( model( torch.cat((x,y_up),dim=1), current_beta, current_gamma ) + y_up )
        return y

        
    def scale_init(self):
        factor  = 0.3*np.e**(1.9*self.scales)/2
        for num, model in enumerate( self.models ):
            model.tail[0].weight = torch.nn.Parameter(model.tail[0].weight/factor)
            #model.tail[0].bias   = torch.nn.Parameter(model.tail[0].bias/factor)
            
            
    def test(self, masks, x1, x2):
        with torch.no_grad():
            y_up    = [0]*self.scales # upscaled prediction from coarser model
            x = [ torch.cat((xi1, xi2), dim=1) for xi1, xi2 in zip(x1,x2) ]
            del x1, x2
            for scale, model in enumerate( self.models ):
                if scale == 0:
                    y_up[scale] = model( x[scale] ) 
                else:
                    y_up = [scale_tensor(y,scale_factor=2)*masks[scale-1] if torch.is_tensor(y) else 0 for y in y_up]
                    y_scale = sum(y_up)
                    y_up[scale] = model(torch.cat((x[scale],y_scale), dim=1))+y_scale
                    del y_scale
            return y_up[-1]
    
    def save_model(self):
        torch.save(self.models, 
                   f'savedModels/{self.net_name}/{self.net_name}.pt')
        
    def save_as(self, name):
        torch.save(self.models, 
                   f'savedModels/{self.net_name}/{self.net_name}_{name}.pt')
        
    def load_model(self):
        try:
            self.models=torch.load(
                f'savedModels/{self.net_name}/{self.net_name}.pt',
                map_location=self.device)
            print('Model loaded succesfully')
            return True
        except FileNotFoundError:
            print('No pre-trained model found')
            return False

    def load_as(self, name):
        try:
            self.models=torch.load(
                f'savedModels/{self.net_name}/{self.net_name}_{name}.pt',
                map_location=self.device)
            print('Model loaded succesfully')
            return True
        except FileNotFoundError:
            print(f'No model called {name} found')
            return False
        
    def num_params(self):
        return sum(p.numel() for p in self.models.parameters() if p.requires_grad)
    
    def maxsize_singlescale(self):
        with torch.set_grad_enabled( False ):
            for cube_size in np.arange(256,1000,64):
                print(f'Trying out size {cube_size}')
                try:
                    y = self.models[-1](torch.ones([1,3,cube_size,cube_size,cube_size]).to('cuda'))
                    del y
                except RuntimeError:
                    return cube_size-64