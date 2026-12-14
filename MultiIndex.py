#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 22:32:57 2026

@author: andi
"""

import pandas as pd
import numpy as np

# 1. Build the row MultiIndex (4 levels, 3×3×2×2 = 36 rows)
row_tuples = [
    (region, product, year, quarter)
    for region in ["North America", "South America", "Europe"]
    for product in ["IoT module", "LoRA repeater", "WAN hotspot"]
    for year in [2023, 2024]
    for quarter in ["Q1", "Q2"]
]
row_index = pd.MultiIndex.from_tuples(
    row_tuples, names=["Region", "Product", "Year", "Quarter"]
)

# 2. Build the column MultiIndex (2 levels, 4×3 = 12 columns)
col_tuples = [
    (metric, stat)
    for metric in ["Revenue", "Cost", "Profit", "Margin"]
    for stat in ["Mean", "Std", "Max"]
]
col_index = pd.MultiIndex.from_tuples(
    col_tuples, names=["Metric", "Statistic"]
)

# 3. Create the DataFrame with random data
rng = np.random.default_rng(seed=42)
df_multiple = pd.DataFrame(
    rng.random((len(row_index), len(col_index))),
    index=row_index,
    columns=col_index,
)

print(df_multiple)
