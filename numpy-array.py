#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 19:57:27 2026

@author: andi
"""
# pylint: disable=invalid-name, superfluous-parens

import numpy as np

Rng = np.random.default_rng(seed=42)

arr_a = Rng.integers(10, 99, size=(100))
arr_b = Rng.integers(0, 1000001, size=(50, 50)) / 1000000.0
