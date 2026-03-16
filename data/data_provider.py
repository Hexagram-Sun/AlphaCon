import qlib
import pandas as pd
import numpy as np
from qlib.constant import REG_CN
from qlib.utils import exists_qlib_data
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
import torch

class AlphaConDataProvider:
    def __init__(self):
        self.provider_uri = "~/.qlib/qlib_data/cn_data"
        self.market = "csi300" 
        self.lookback_window = 60 
        
        self.train_time = ("2012-01-01", "2022-12-31")
        self.val_time = ("2023-01-01", "2023-12-31")
        self.test_time = ("2024-01-01", "2025-04-01")
        
        self.raw_features = ["$open", "$high", "$low", "$close", "$volume", "$vwap"]
        
        self._init_qlib()
        self.dataset = self._build_dataset()
        self._prepare_cache()

    def _init_qlib(self):
        if not exists_qlib_data(self.provider_uri):
            raise FileNotFoundError(f"Qlib data not found in {self.provider_uri}.")
        qlib.init(provider_uri=self.provider_uri, region=REG_CN)
        print("Qlib initialized successfully.")

    def _build_dataset(self):
        infer_processors = [
            {"class": "RobustZScoreNorm", "kwargs": {"clip_outlier": True, "fields_group": "feature"}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ]
        
        data_handler_config = {
            "start_time": self.train_time[0],
            "end_time": self.test_time[1],
            "fit_start_time": self.train_time[0],
            "fit_end_time": self.train_time[1],
            "instruments": self.market,
            "infer_processors": infer_processors,
            "learn_processors": [{"class": "DropnaLabel"}],
            "data_loader": {
                "class": "QlibDataLoader",
                "kwargs": {
                    "config": {
                        "feature": self.raw_features,
                        "label": ["Ref($close, -2) / Ref($close, -1) - 1"] 
                    }
                }
            }
        }
        
        handler = DataHandlerLP(**data_handler_config)
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": self.train_time,
                "val": self.val_time,
                "test": self.test_time,
            }
        )
        return dataset

    def _prepare_cache(self):
        print("Preparing data caches, this might take a moment...")
        self.df_train = self.dataset.prepare("train", col_set=["feature", "label"])
        self.df_val = self.dataset.prepare("val", col_set=["feature", "label"])
        self.df_test = self.dataset.prepare("test", col_set=["feature", "label"])
        print("Data loaded into memory.")

    def get_context_and_future_data(self, target_date, phase="train", H=5):
        if phase == "train":
            df = self.df_train
        elif phase == "val":
            df = self.df_val
        else:
            df = self.df_test

        
        mask_history = df.index.get_level_values('datetime') <= pd.to_datetime(target_date)
        df_history = df[mask_history]
        
        available_dates = df_history.index.get_level_values('datetime').unique().sort_values()
        if len(available_dates) < self.lookback_window:
            return None, None
            
        context_dates = available_dates[-self.lookback_window:]
        C_t_df = df_history[df_history.index.get_level_values('datetime').isin(context_dates)]
        
        mask_future = df.index.get_level_values('datetime') > pd.to_datetime(target_date)
        df_future = df[mask_future]
        future_dates = df_future.index.get_level_values('datetime').unique().sort_values()[:H]
        D_future_df = df_future[df_future.index.get_level_values('datetime').isin(future_dates)]
        
        return C_t_df['feature'], D_future_df['label']
    
    def get_real_data_slices(self, target_date, H=5, phase="train"):
        df = getattr(self, f"df_{phase}")
        target_dt = pd.to_datetime(target_date)
        
        past_dates = df.index.get_level_values('datetime')[
            df.index.get_level_values('datetime') <= target_dt
        ].unique().sort_values()
        
        if len(past_dates) < self.lookback_window:
            return None, None, None, None 
            
        context_dates = past_dates[-self.lookback_window:]
        C_t_df = df[df.index.get_level_values('datetime').isin(context_dates)]
        
        future_dates = df.index.get_level_values('datetime')[
            df.index.get_level_values('datetime') > target_dt
        ].unique().sort_values()
        
        if len(future_dates) < H:
            return None, None, None, None 
            
        eval_dates = future_dates[:H]
        D_future_df = df[df.index.get_level_values('datetime').isin(eval_dates)]
        
        return C_t_df['feature'], C_t_df['label'], D_future_df['feature'], D_future_df['label']

    def df_to_tensor(self, C_t_feature_df):
        dates = C_t_feature_df.index.get_level_values('datetime').unique()
        instruments = C_t_feature_df.index.get_level_values('instrument').unique()
        
        L = len(dates)
        N = len(instruments)
        F = C_t_feature_df.shape[1]
        
        idx = pd.MultiIndex.from_product([dates, instruments], names=['datetime', 'instrument'])
        aligned_df = C_t_feature_df.reindex(idx).fillna(0.0) 
        
        array_3d = aligned_df.values.reshape(L, N, F)
        
        array_3d = array_3d.transpose(1, 0, 2)
        
        tensor = torch.tensor(array_3d, dtype=torch.float32).unsqueeze(0)
        return tensor

if __name__ == "__main__":
    provider = AlphaConDataProvider()
    C_t, D_future = provider.get_context_and_future_data("2021-06-01", phase="train", H=5)
    if C_t is not None:
        print(f"Context features shape: {C_t.shape}") 
        print(f"Future labels shape: {D_future.shape}")