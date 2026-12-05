#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:53:27 2026

@author: andi
"""
import time

for __ in range(3):
    time.sleep(1)
raise Exception('This is an error!')
