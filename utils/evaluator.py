import pandas as pd
import numpy as np
import traceback

class PandasAlphaEvaluator:
    def __init__(self, logger=None):
        self.logger = logger
        
    def execute_expression(self, expression: str, data_df: pd.DataFrame):
        grouped = data_df.groupby(level='instrument')
        res_list = []
        
        env = {
            'pd': pd,
            'np': np,
        }
        
        try:
            for _, data_stock in grouped:
                env['data_stock'] = data_stock 
                res = eval(expression, env)
                
                if isinstance(res, np.ndarray):
                    res = pd.Series(res, index=data_stock.index)
                elif isinstance(res, pd.DataFrame): 
                    res = res.iloc[:, 0]
                res_list.append(res)
                
            return pd.concat(res_list).rename('score')
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to execute {expression}: {e}")
            return None

    def calc_marginal_contribution(self, current_scores: pd.Series, new_scores: pd.Series, labels: pd.Series):
        if current_scores is None or current_scores.empty:
            df = pd.concat([new_scores, labels], axis=1).dropna()
            if df.empty: return 0.0
            return df.groupby(level='datetime').apply(lambda x: x.iloc[:, 0].corr(x.iloc[:, 1])).mean()
            
        combined = (current_scores + new_scores) / 2.0
        
        df_before = pd.concat([current_scores, labels], axis=1).dropna()
        ic_before = df_before.groupby(level='datetime').apply(lambda x: x.iloc[:, 0].corr(x.iloc[:, 1])).mean()
        
        df_after = pd.concat([combined, labels], axis=1).dropna()
        ic_after = df_after.groupby(level='datetime').apply(lambda x: x.iloc[:, 0].corr(x.iloc[:, 1])).mean()
        
        return ic_after - ic_before

    def calculate_backtest_metrics(self, scores: pd.Series, labels: pd.Series, prices: pd.Series=None):
        if scores is None or scores.empty:
            return np.zeros((3, 60))
            
        df = pd.concat([scores.rename('score'), labels.rename('label')], axis=1).dropna()
        if df.empty:
            return np.zeros((3, 60))
            
        daily_ic = df.groupby(level='datetime').apply(lambda x: x['score'].corr(x['label'], method='spearman'))
        
        weights = df['score'].groupby(level='datetime').apply(lambda x: x.rank() / x.rank().sum())
        turnover = weights.groupby(level='instrument').diff().abs().groupby(level='datetime').sum()
        
        def calc_spread(group):
            if len(group) < 5: return 0.0
            q_top = group['score'].quantile(0.8)
            q_bot = group['score'].quantile(0.2)
            ret_top = group.loc[group['score'] >= q_top, 'label'].mean()
            ret_bot = group.loc[group['score'] <= q_bot, 'label'].mean()
            return ret_top - ret_bot
            
        spread = df.groupby(level='datetime').apply(calc_spread)
        
        metrics = pd.concat([daily_ic, turnover, spread], axis=1).fillna(0)
        metrics.columns = ['IC', 'Turnover', 'Spread']
        
        metric_array = metrics.values[-60:].T 
        if metric_array.shape[1] < 60:
            pad_width = 60 - metric_array.shape[1]
            metric_array = np.pad(metric_array, ((0, 0), (pad_width, 0)), mode='constant')
            
        return metric_array