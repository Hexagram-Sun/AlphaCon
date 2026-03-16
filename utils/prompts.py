import json


SEED_FEATURES = [
    {
        "name": "idmax_60_days", 
        "description": "The number of days between current date and previous highest price date in recent 60 days.",
        "expression": "data_stock['$close'].rolling(window=60).apply(lambda x: ((len(x) - 1) - x.argmax()) / len(x), raw=True)"
    },
    {
        "name": "close_log_volume_change_corr_60_days", 
        "description": "Correlation between close price percentage change and log volume percentage change over 60 days.",
        "expression": "data_stock['$close'].pct_change().rolling(window=60, min_periods=1).corr(np.log(data_stock['$volume'] + 1).pct_change())"
    },
    {
        "name": "gain_div_change_60_days", 
        "description": "The total gain divided by the absolute total price changed over 5 days.",
        "expression": "(data_stock['$close'] - data_stock['$close'].shift(1)).clip(lower=0).rolling(window=5).sum() / ((data_stock['$close'] - data_stock['$close'].shift(1)).abs().rolling(window=5).sum() + 1e-12)"
    },
    {
        "name": "price_position_60_days", 
        "description": "Represents the price position between upper and lower resistant prices for past 60 days.",
        "expression": "(data_stock['$close'] - data_stock['$low'].rolling(window=60, min_periods=1).min()) / (data_stock['$high'].rolling(window=60, min_periods=1).max() - data_stock['$low'].rolling(window=60, min_periods=1).min() + 1e-12)"
    },
    {
        "name": "go_down_percentage_60_days", 
        "description": "The percentage of days in the past 60 days that the price went down.",
        "expression": "data_stock['$close'].diff(1).rolling(window=60, min_periods=1).apply(lambda x: (x < 0).mean())"
    }
]

FORMATTED_EXAMPLES = "\n\n".join([json.dumps(f, indent=2) for f in SEED_FEATURES])


PROPOSER_PROMPT_TEMPLATE = """You are a seasoned quantitative researcher developing alpha factors for next-day stock return prediction.
The historical stock data is provided as a Pandas DataFrame named `data_stock` with a datetime index.
Available columns (features): ['$open', '$high', '$low', '$close', '$volume', '$vwap'].

You can use pandas rolling operations, quantile, rank, corr, diff, shift, or apply with lambda. You can also use numpy operations like np.sign, np.log, np.abs.

Here are some examples of high-quality, valid alpha factors:
{examples}

Currently, the following expressions are already included in the portfolio:
{existing_formulas}

Please propose EXACTLY ONE new, highly predictive alpha factor that captures a different market dynamic than the existing ones.
Return ONLY a valid JSON dictionary containing "name", "description", and "expression". Do NOT wrap it in markdown code blocks like ```json.

Output JSON:
"""


REFINER_PROMPT_TEMPLATE = """You are a seasoned quantitative researcher refining an alpha factor.
The historical stock data is provided as a Pandas DataFrame named `data_stock` with a datetime index.
Available columns (features): ['$open', '$high', '$low', '$close', '$volume', '$vwap'].

Draft Formula Expression:
{draft_expr}

During historical backtesting, the diagnosis module identified weaknesses in this draft formula and provided the following diagnostic guidance:
{advice}

Please strictly follow the diagnostic guidance to modify and improve the Draft Formula. For instance, you might need to add smoothing (.rolling(X).mean()), neutralize market exposure (.rank()), or change the lookback window.
Return ONLY a valid JSON dictionary containing the refined factor with "name", "description", and "expression". Do NOT wrap it in markdown code blocks.

Output JSON:
"""

def get_proposer_prompt(existing_formulas_list):
    if not existing_formulas_list:
        existing_formulas_str = "None. This is the first factor."
    else:
        existing_formulas_str = "\n".join([f"- {expr}" for expr in existing_formulas_list])
        
    return PROPOSER_PROMPT_TEMPLATE.format(
        examples=FORMATTED_EXAMPLES,
        existing_formulas=existing_formulas_str
    )

def get_refiner_prompt(draft_expr, advice_text):
    return REFINER_PROMPT_TEMPLATE.format(
        draft_expr=draft_expr,
        advice=advice_text
    )