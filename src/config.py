from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "financial_ratios.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FEATURES = ['Return On Capital Employed', 'ROE', 'Return On Assets', 'Return On Tangible Assets', 'Operating Profit Margin', 'Gross Profit Margin', 'Net Profit Margin', 'Debt Equity Ratio', 'Interest Coverage', 'Current Ratio', 'Asset Turnover', 'Inventory Turnover', 'Income Quality', 'Free Cash Flow Yield', 'Enterprise Value Over Ebitda', 'Market Cap', 'Dividend Yield', 'Revenue Per Share']
TARGET = "Price Fair Value"
