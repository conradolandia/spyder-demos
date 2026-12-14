#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  8 10:41:17 2026

@author: andi
"""

import time


MSG = "I love Spyder!"
msg = ""

for i in range(40):
    time.sleep(0.3)
    print(f"[{i}]", end=" ")
    if msg != MSG:
        msg += MSG[i]

print("\nDone!")

print(msg)
