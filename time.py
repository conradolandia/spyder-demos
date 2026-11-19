#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  8 10:41:17 2026

@author: andi
"""

import time

text = "\nhello world!"

for i in range(40):
    time.sleep(0.5)
    print(f"[{i}]", end=" ")

print(text)
