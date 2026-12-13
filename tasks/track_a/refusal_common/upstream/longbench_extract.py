"""Unchanged extraction from THUDM/LongBench pred.py, commit2e00731f8d0bff23dc4325161044d0ed8af94c1e.

MIT License, Copyright (c)2023 THU-KEG & Zhipu AI.
Full notice is retained in upstream/LONGBENCH_LICENSE.
"""
import re


def extract_answer(response):
    response = response.replace('*', '')
    match = re.search(r'The correct answer is \(([A-D])\)', response)
    if match:
        return match.group(1)
    else:
        match = re.search(r'The correct answer is ([A-D])', response)
        if match:
            return match.group(1)
        else:
            return None
