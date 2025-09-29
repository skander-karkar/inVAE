from typing import Literal
from torch import nn
import torch
import numpy as np
from torch import distributions as dist
from torch import Tensor
import lightning as L
from torch import optim
from data import preprocess_batch
from  anndata.experimental.multi_files._anncollection import AnnCollectionView

    
class Normal():
    def __init__(self, device = Literal['cpu', 'cuda', 'mps']):
        self.device = device
        self.c = 2 * np.pi * torch.ones(1).to(self.device)
        self._dist = dist.normal.Normal(torch.zeros(1).to(self.device), torch.ones(1).to(self.device))
        self.name = 'gauss'

    def sample(self, mu, v):
        mu, v = mu.to(self.device), v.to(self.device)
        eps = self._dist.sample(mu.size()).squeeze()
        scaled = eps.mul(v.sqrt())
        return scaled.add(mu)

    def log_pdf(self, x, mu, v, reduce=True, param_shape=None):
        """compute the log-pdf of a normal distribution with diagonal covariance"""
        x, mu, v = x.to(self.device), mu.to(self.device), v.to(self.device)
        if param_shape is not None:
            mu, v = mu.view(param_shape), v.view(param_shape)
        lpdf = -0.5 * (torch.log(self.c) + v.log() + (x - mu).pow(2).div(v))
        if reduce:
            return lpdf.sum(dim=-1)
        else:
            return lpdf

class MLP(nn.Module):

    def __init__(
        self, 
        input_dim: int, 
        output_dim: int = 128, 
        hidden_dim: int = 128, 
        n_layers: int = 2, 
        activation: Literal['none', 'relu', 'lrelu'] = 'relu', 
        slope: float = 0.1, 
        end_act: bool = False, 
        batch_norm: bool = False,
        dropout: int = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.end_act = end_act
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.dims = [self.input_dim] + [hidden_dim] * (self.n_layers - 1) + [self.output_dim]
        layers = []       
        for i in range(self.n_layers):
            layers.append(nn.Linear(self.dims[i], self.dims[i + 1]))
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(self.dims[i + 1], momentum = 0.01, eps = 0.001))
            if activation in ['relu', 'lrelu'] and (i < self.n_layers - 1 or self.end_act):
                layers.append(nn.ReLU() if activation == 'relu' else nn.LeakyReLU(negative_slope = slope))
            if self.dropout > 0:
                layers.append(nn.Dropout(p = self.dropout))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for i in range(len(self.layers)):
            x = self.layers[i](x)
        return x
    
    
class inVAE(nn.Module):
    
    def __init__(self, 
                 data_dim: int,
                 inv_covar_dim: int,
                 spur_covar_dim: int,
                 latent_dim_inv: int = 10, 
                 latent_dim_spur: int = 1,
                 hidden_dim: int = 128, 
                 n_layers: int = 2,
                 activation: Literal['none', 'relu', 'lrelu'] = 'relu',
                 inv_covar_keys: list[str] = ['celltype'],
                 spur_covar_keys: list[str] = ['batch', 'sample'],
                 slope: float = 0.1,
                 batch_norm: bool = False,
                 dropout: float = 0.1,
                 beta: float = 1.0,  
                 device: Literal['cpu', 'cuda', 'mps'] = 'cpu'): 
        
        super().__init__()
        self.data_dim = data_dim
        self.latent_dim_inv = latent_dim_inv
        self.latent_dim_spur = latent_dim_spur  
        self.latent_dim = latent_dim_inv + latent_dim_spur
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.inv_covar_dim = inv_covar_dim
        self.spur_covar_dim = spur_covar_dim
        self.inv_covar_keys = inv_covar_keys
        self.spur_covar_keys = spur_covar_keys
        self.beta = beta
        
        self.encoder_dist = Normal(device)
        self.decoder_dist_fct = Normal(device)
        self.prior_dist_inv = Normal(device)
        self.prior_dist_spur = Normal(device)
        

        self.prior_nn_inv = MLP(
            self.inv_covar_dim, 
            hidden_dim, 
            hidden_dim, 
            n_layers - 1, 
            activation = activation, 
            slope = slope, 
            end_act = True, 
            batch_norm = False
        )
        self.prior_mean_inv = nn.Linear(hidden_dim, self.latent_dim_inv)
        self.logl_inv = nn.Linear(hidden_dim, self.latent_dim_inv)
        
        self.prior_nn_spur = MLP(
            self.spur_covar_dim, 
            hidden_dim, 
            hidden_dim, 
            n_layers - 1, 
            activation = activation, 
            slope = slope, 
            end_act = True, 
            batch_norm = False
        )
        self.prior_mean_spur = nn.Linear(hidden_dim, self.latent_dim_spur)
        self.logl_spur = nn.Linear(hidden_dim, self.latent_dim_spur)
        
        input_dim_decoder = self.latent_dim
        
        self.f = MLP(
                input_dim_decoder,
                self.data_dim, 
                hidden_dim, 
                n_layers, 
                activation = activation,
                slope = slope,
                batch_norm = batch_norm,
                dropout = dropout
            )
            
        self.decoder_var = 0.01 * torch.ones(1).to(device)
        
        self.shared_encoder = MLP(
            input_dim = self.data_dim + self.inv_covar_dim + self.spur_covar_dim, 
            output_dim = hidden_dim, 
            hidden_dim = hidden_dim, 
            n_layers = n_layers - 1, 
            activation = activation, 
            slope = slope,
            batch_norm = batch_norm,
            dropout = dropout,
            end_act = True
        )
        self.g = nn.Linear(hidden_dim, self.latent_dim)
        self.logv = nn.Linear(hidden_dim, self.latent_dim)
        
        
    def encode(self, x, inv_covar, spur_covar):
        xde = torch.cat((x, inv_covar.view(-1, self.inv_covar_dim), spur_covar.view(-1, self.spur_covar_dim)), 1)
        h = self.shared_encoder(xde)
        g = self.g(h)
        logv = self.logv(h)
        return g, (logv.exp() + 1e-4)
    
    def decode(self, z):
        f = self.f(z)
        return f, self.decoder_var
    
    def prior(self, inv_covar, spur_covar):
        prior_shared_inv = self.prior_nn_inv(inv_covar)
        prior_mean_inv = self.prior_mean_inv(prior_shared_inv)
        logl_inv = self.logl_inv(prior_shared_inv).exp() + 1e-4
        prior_shared_spur = self.prior_nn_spur(spur_covar)
        prior_mean_spur = self.prior_mean_spur(prior_shared_spur)
        logl_spur = self.logl_spur(prior_shared_spur).exp() + 1e-4
        return (prior_mean_inv, prior_mean_spur), (logl_inv, logl_spur)
    
    def sample_latent(self, x, inv_covar, spur_covar):
        encoder_params = self.encode(x, inv_covar, spur_covar)
        z = self.encoder_dist.sample(*encoder_params)
        return z
    
    def forward(self, x, inv_covar, spur_covar):
        prior_params_mean, prior_params_var = self.prior(inv_covar, spur_covar)
        encoder_params = self.encode(x, inv_covar, spur_covar)
        z = self.encoder_dist.sample(*encoder_params)
        decoder_params = self.decode(z)
        return decoder_params, encoder_params, z, prior_params_mean, prior_params_var
    
    def elbo(self, x, inv_covar, spur_covar):
        decoder_params, (g, v), z, prior_params_mean, prior_params_var = self.forward(x, inv_covar, spur_covar)
        log_px_z = self.decoder_dist_fct.log_pdf(x, *decoder_params)
        log_qz_xde = self.encoder_dist.log_pdf(z, g, v)
        # Prior parts
        # invariant latent space
        log_pzi_d = self.prior_dist_inv.log_pdf(z[:, :self.latent_dim_inv], prior_params_mean[0], prior_params_var[0])
        # Spurious latent space
        log_pzs_e = self.prior_dist_spur.log_pdf(z[:, self.latent_dim_inv:], prior_params_mean[1], prior_params_var[1])
        return - (log_px_z + self.beta * (log_pzi_d + log_pzs_e - log_qz_xde)).mean(), z


        
        
class LightningModule(L.LightningModule):
    
    def __init__(self, model: inVAE, lr_train: float = 1e-3, weight_decay: float = 1e-6):
        super().__init__()
        self.model = torch.compile(model)
        self.lr_train = lr_train    
        self.weight_decay = weight_decay
        self.save_hyperparameters(ignore = ['model'])
        
    def _loss(self, batch: dict[str, Tensor], mode: Literal['train', 'valid']) -> Tensor:
        """loss

        Args:
            batch (Dict[str, Tensor]): generic batch, what your dataloader returns
            mode (Literal['train', 'valid']): who's calling

        Returns:
            Tensor: loss
        """
        loss = self.model.elbo(**batch)[0]
        self.log(mode + "_loss", loss, prog_bar = True, sync_dist = True, on_step = True, on_epoch = True, batch_size = batch['x'].size(0))
        return loss
    
    def training_step(self, batch: AnnCollectionView) -> Tensor:
        """training step

        Args:
            batch (Union[Tuple[Tensor], Dict[str, Tensor]]): generic batch, what your dataloader returns
            
        Returns:
            Tensor: loss
        """
        batch = preprocess_batch(batch, self.model.inv_covar_keys, self.model.spur_covar_keys, self.device)
        loss = self._loss(batch, 'train')
        return loss
    
    def validation_step(self, batch: AnnCollectionView) -> None:
        """validation step

        Args:
            batch (AnnCollectionView): generic batch, what your dataloader returns
            
        Returns:
            Tensor: loss
        """
        
        batch = preprocess_batch(batch, self.model.inv_covar_keys, self.model.spur_covar_keys, self.device)
        self._loss(batch, 'valid')
        
    def configure_optimizers(self) -> dict[str, optim.Optimizer]:
        """Put the optimizer in a dictionary with key 'optimizer' and the scheduler with key 'lr_scheduler'
        
        Returns:
            dict[str, optim.Optimizer]: optimizer and scheduler"""

        out = dict()
        out['optimizer'] = optim.Adam(self.parameters(), lr = self.lr_train, weight_decay = self.weight_decay)
        return out
    
    
    
    


