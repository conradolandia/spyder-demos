#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 17:47:39 2026

@author: andi
"""

from sympy import *

x, alpha = symbols('x alpha')
Integral(sqrt(2)*pi*exp(-alpha*x), (x, -oo, oo))
