from anndata import AnnData
from anndata.experimental.pytorch import AnnLoader
from sklearn.preprocessing import OneHotEncoder
from typing import Literal
import numpy as np
from  anndata.experimental.multi_files._anncollection import AnnCollectionView
import torch
from torch import Tensor
from pydantic import BaseModel


def covar_dims(adata: AnnData, inv_covar_keys: list[str], spur_covar_keys: list[str]) -> tuple[int, int]:
     inv_covar_dim = sum([adata.obs[covar].nunique() for covar in inv_covar_keys])
     spur_covar_dim = sum([adata.obs[covar].nunique() for covar in spur_covar_keys])
     return inv_covar_dim, spur_covar_dim

def create_dataloader(
        adata: AnnData,
        inv_covar_keys: list[str],
        spur_covar_keys: list[str],
        device: Literal['cpu', 'cuda'] = 'cpu',
        shuffle: bool = True,
        batch_size: int = 2
    ) -> AnnLoader:  

     dict_encoders = {}
     obs_encoders = {}
     
     for covar in inv_covar_keys + spur_covar_keys:
          dict_encoders[covar] = OneHotEncoder(sparse_output = False, dtype = np.float32, handle_unknown = 'ignore')
          dict_encoders[covar].fit(adata.obs[covar].to_numpy()[:, None])
          obs_encoders[covar] = lambda s, covar = covar: dict_encoders[covar].transform(s.to_numpy()[:, None])
          
     encoders = {'obs' : obs_encoders}
     use_cuda = (device == 'cuda')
     data_loader = AnnLoader(adata, batch_size = batch_size, shuffle = shuffle, use_cuda = use_cuda, convert = encoders)
     return data_loader


def preprocess_batch(batch: AnnCollectionView, 
                     inv_covar_keys: list[str], 
                     spur_covar_keys: list[str], 
                     device: Literal['cpu', 'mps', 'gpu'] = 'cpu'
                     ) -> dict[str, Tensor]:
     return {'x' : batch.X.to(device), 
             'inv_covar' : torch.cat([batch.obs[covar].float() for covar in inv_covar_keys], dim = 1).to(device),
             'spur_covar' : torch.cat([batch.obs[covar].float() for covar in spur_covar_keys], dim = 1).to(device)}