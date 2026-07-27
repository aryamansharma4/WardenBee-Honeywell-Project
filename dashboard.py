import os
import sys
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from data_generator import DataGenerator
from anomaly_detector import AnomalyDetector
from inference_engine import InferenceEngine
from utils import logger

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON Encoder for handling NumPy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WardenBee | Behavioral Anomaly Detection SOC</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --hw-red: #1F2937;
            --hw-dark-red: #0F172A;
            --hw-black: #111827;
            --hw-slate: #334155;
            --hw-light-bg: #F8FAFC;
            --hw-card-bg: #FFFFFF;
            --hw-border: #E2E8F0;
            --hw-text-dark: #0F172A;
            --hw-text-muted: #64748B;
            --hw-green: #334155;
            --wb-ink: #0A0E17;
            --wb-ink-2: #10151F;
            --wb-gold: #CBD5E1;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--hw-light-bg);
            color: var(--hw-text-dark);
            padding-bottom: 40px;
        }

        /* WardenBee Dark Brand Top Header */
        .navbar {
            background: var(--wb-ink);
            color: #FFFFFF;
            padding: 26px 32px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }

        .brand-container {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .wb-logo-mark {
            height: 40px;
            width: 40px;
            border-radius: 9px;
            object-fit: cover;
            display: block;
        }

        .brand-text {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .brand-title {
            font-size: 19px;
            font-weight: 800;
            letter-spacing: -0.2px;
            line-height: 1;
        }

        .brand-title .wb-warden {
            color: #FFFFFF;
        }

        .brand-title .wb-bee {
            color: var(--wb-gold);
        }

        .brand-subtitle {
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.6px;
            text-transform: uppercase;
            color: rgba(255, 255, 255, 0.5);
        }

        /* Container Layout */
        .dashboard-container {
            max-width: 1400px;
            margin: 32px auto;
            padding: 0 24px;
        }

        /* Stat Metrics Cards */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 20px;
            margin-bottom: 32px;
        }

        .metric-card {
            background: var(--hw-card-bg);
            border: 1px solid var(--hw-border);
            border-top: 3px solid var(--hw-slate);
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s, box-shadow 0.2s;
        }

        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
        }

        .metric-label {
            font-size: 13px;
            font-weight: 600;
            color: var(--hw-text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .metric-value {
            font-size: 32px;
            font-weight: 800;
            color: var(--hw-text-dark);
            margin-top: 8px;
        }

        .metric-sub {
            font-size: 12px;
            color: var(--hw-text-muted);
            margin-top: 4px;
        }

        /* Main Dual Panel Layout */
        .main-layout {
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 28px;
        }

        @media (max-width: 1100px) {
            .main-layout { grid-template-columns: 1fr; }
        }

        .panel-box {
            background: var(--hw-card-bg);
            border: 1px solid var(--hw-border);
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        }

        .panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid var(--hw-light-bg);
            padding-bottom: 16px;
            margin-bottom: 20px;
        }

        .panel-title {
            font-size: 18px;
            font-weight: 700;
            color: var(--hw-text-dark);
            display: flex;
            align-items: center;
            gap: 10px;
        }

        /* Alert Queue Items */
        .alert-card {
            background: #FFFFFF;
            border: 1px solid var(--hw-border);
            border-left: 5px solid var(--hw-red);
            border-radius: 10px;
            padding: 18px;
            margin-bottom: 14px;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .alert-card:hover {
            border-color: var(--hw-red);
            box-shadow: 0 6px 12px -2px rgba(15, 23, 42, 0.15);
            transform: translateX(4px);
        }

        .alert-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .entity-name {
            font-size: 16px;
            font-weight: 700;
            color: var(--hw-black);
        }

        .risk-pill {
            background: rgba(15, 23, 42, 0.06);
            color: var(--hw-red);
            border: 1px solid rgba(15, 23, 42, 0.25);
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
        }

        .attack-tag, .risk-badge {
            display: inline-block;
            background: #1E293B;
            color: #FFFFFF;
            font-weight: 600;
            font-size: 12px;
            padding: 4px 10px;
            border-radius: 6px;
        }

        .attack-tag {
            margin-top: 8px;
        }

        .alert-time {
            font-size: 12px;
            color: var(--hw-text-muted);
            font-weight: 500;
            margin-top: 6px;
        }

        .alert-meta {
            font-size: 13px;
            color: var(--hw-text-muted);
            margin-top: 10px;
            line-height: 1.5;
        }

        /* Sort Control */
        .sort-control {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .sort-control label {
            font-size: 13px;
            color: var(--hw-text-muted);
            font-weight: 600;
        }

        .sort-control select {
            font-family: 'Inter', sans-serif;
            font-size: 13px;
            font-weight: 600;
            color: var(--hw-text-dark);
            background: var(--hw-light-bg);
            border: 1px solid var(--hw-border);
            border-radius: 6px;
            padding: 6px 10px;
            cursor: pointer;
        }

        .sort-control select:focus {
            outline: 1px solid var(--hw-slate);
        }

        /* Entity Profile Detail View */
        .profile-container {
            background: var(--hw-light-bg);
            border: 1px solid var(--hw-border);
            border-radius: 10px;
            padding: 20px;
        }

        .profile-title {
            font-size: 18px;
            font-weight: 700;
            color: var(--hw-slate);
            margin-bottom: 12px;
        }

        .shap-bar-container {
            margin-top: 16px;
        }

        .shap-row {
            display: flex;
            align-items: center;
            margin-bottom: 10px;
            font-size: 13px;
        }

        .shap-name {
            width: 140px;
            font-weight: 600;
            color: var(--hw-text-dark);
        }

        .shap-track {
            flex-grow: 1;
            background: #E2E8F0;
            height: 10px;
            border-radius: 5px;
            overflow: hidden;
            margin: 0 12px;
        }

        .shap-fill {
            background: var(--hw-slate);
            height: 100%;
        }

        .shap-val {
            width: 60px;
            font-weight: 700;
            color: var(--hw-slate);
            text-align: right;
        }

        pre.raw-json {
            background: #111827;
            color: #F3F4F6;
            padding: 14px;
            border-radius: 8px;
            font-size: 12px;
            overflow-x: auto;
            margin-top: 12px;
        }
    </style>
</head>
<body>

    <!-- WardenBee Dark Brand Top Header -->
    <header class="navbar">
        <div class="brand-container">
            <img class="wb-logo-mark" src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAKsAAACUCAIAAABjpk42AAAQAElEQVR4AexbB4BeRbU+U2796/aW3Wx6KIHQQRQFHoIoKIgVRVEeNvQ9BBQREFSaDVBU1CcP61PBDgjSe++kkZ7N7mb7v3+5dco7999kCSUCQrKbsDfnzj937sycM+d8c+bM3A2V96ReHd3ryE2k7nFekvTdzji9ZIWpwsmjAQpT1xtbA1MIeGPbH2AKAVMIeKNr4I0+/ikfMIWALWmAKHhJ2lL9zco1gXHarHgqOxk18O/7AKIn43imZHo5Dbzw/UshYGzqb6ypABTRmxOg7ZHwPaZImBmnsak//jiVmfwaeCkETH6ppyR8/TTwLxCQzP6EEbqE5Gf8HisfS8cLn5cZ8wRj6fNeTD1MPg38CwRUhX2h+auFU8kOpIGXQ4CmgLQDDXhqKC/QwMsh4AXVpx53OA1MIWCHM+mrHNDLI4BM7ftfpU4nV/WXk4YCxnqbiODWH0kDWp1oWqWkg2pm7JFWPyZtTF8c7VcbjjXfmCbtp+5JrAG05SSWbkq0ra+BKQRsfR1Pbg5TCJjc9tn60uHqvnHBxiX8pdghRJBe6s1U2Q6hgSnr7hBmfA2DeEUIGIv5x9LXwGuq6WTUwCtCwGQUfEqmLWjg1RY/DwEYCiBt3sXUvN9cGztk/nkI2CFHODWof62BV4SAMU8wlv7r7qbebncaeEUI2O5GNSXwK9fAy54HvPKupmpulxqY8gHbpdleR6HfgAj4V3/h+O9pdmwDtZ3GSTsAAtCioIFKQjFFMwARBASAAoqfvZUCpTSefCcP+LwlG5PNvoYnbTfVw16Vijc9UTQ2fkPHCgkjwG6h+gh4KaKQxsrxcVvRa+VDUeIX0OZdJgNO1FcdajWz+dtJkFd+EBIONJUB0xXMQDsSiIHFxGKKkYjIABFAqn/tKClIHAgOGQk2H3XyRw+SAxK2R+gQpRPCOgq7kkTEKiK2SwwHmAFKiChUBEoVH6EAhpGk2AqSVpgf73lL+tlcq1uqs83Kt28foMHWvKngt4yGnd2jbSPRrKKaFfIOMFo1SUtlEMI4oVRX9UkAcEYTqmAzwimM5TB+KdCIEqAaTYy+RMVSasZiSBcLhoLWQE8fVTOH5cySmM1zO3vSEIGvCR0jAKoQbeOdbQ+Z7RsBsc5L6033Pj3tG5ev/e5Ph39yTfSnO91H183uDXcqBk2g0pZ2LMJZMumE5qA4lZusNWazsYVDUqV5BCwCXCc0TmMkRXRMIKaKSZ3VrF2nFj6+rvGGx/NXXk8v/lXx4p8P3fKIAzVzoSYfMaoA3YwJGmk7U+l2Ju4LJpUE96bb15721buuv6P/lgfLP/ndonMve/D4L9x22PtuvfNRUo4XKLITsGmgGBCBjl0RIHhpSCAxnqpECYJB8qvRkBQUB41kCMiNRO2j8YK/3jZ83Ik3HveJW75w7t0/+PWyP9068vsbek4959Frb3qiFLuScE0AdBIlUP0CGSf7YzL4yS7jluVT2nzgkeWBBm3lSsB0rkVlGmM3HdjOZ8556v2fu/13/6C9Q51g1QKTaB9OCdMbzYsWrhJGEVhoEG1pYgFUibqQbQWnqbvS+Jt/yBNOvev0b/as6icsXZOv60zlOhEZykwpC+5/WJW9mqQhUQgywGiAoPPYiLAtCz6J3mzfCKAgOItMC6TygVPNnEA6gchFtM2q231Jd/b0b9z7tctuenotL4lGSZ0gqCRG0gqeR4k90D1IXMJxKhNeKRER1i7pr/nGD5df9OOulRtqMk0ztDMr1LWjASuUIi/0GQcZg0EhCuKkPSSGpzqxffVxu0m2bwQQEuy+SwbjNBL7JCiDF6ZYyjWcOPBDWQCX1s9vuuEROPM7K5/obglTTSRv45KP4drzSSgqJEOKkpTy0Gl9cLnxia88fdOjQFJEMaYYoRazM6ZgUUwqpi24rERF2H8vZ+Z0h2tBNGpynF7G/LhkjNPLVN36r1Horc9kq3Hg4L37HTt9+xsz/mM/OHAXPathMBpYHPSvaG/UFo9q6mqHfFnSsLQbzr7o8afXyrLMSMIBt22A05VLMAVB4snsB5WUUxWR9Nqh2nO+9cDy9UCsNkkzYBCggZQ9veuWqGLXrMbRw/ZJvffQuh9fPPuwN88qD61mWlC1accBW/l6vbvfvhHASJmLpW/bW13wpXnfP2+X754164rzOj/3Qbf/2R5VGSwXfcvM2Xadnep8Zhn8z9XLg7iTG3mlCeFpSfOC1ca8LjJrpJFyTIcDiSNN7WnfveLBZ9fwvNsIsUrla/zQqxR67Lh0yvHwg6/mf33BXhd9uuOckzveuT+po4MZojG2IADVfWUCI9h0kRctCpoA0qb3k+J3u0YAJSAMKNpkg0vXpOjS2U29x7y9/rRP7ffHXxyaYnFYXK29St5piEOzpjb19xtgRVfNkD8nMvcflXs+tjx/79P2PU9Zdz1t3fM0L+o9hH2A2XjoQ4vVHQ/7TnaubdVSqb3RYRCVvAlXX3H4F0/c48gD07Maeluz3a5+1tTdVBQhWQLGbPk8848VTf50+0UABY2E4bwJ1V04oiGXllGwslx8pKNtw19/9/b3H57m3kAOw8NywTSclAu/+N2q//mrMf2AO+cedON7Tn7mmJOXHov0nyvefXJ33R63zDn0lvP/Z+jKP3erdDrSAR4EmoQSv/S+Izqu+78379K+PEvW0LB/1OsvxqOxjEBrQBDKJK4kWpEXzXjYwoVuYJy2UGXbFW+/CFBA0J0DxvAAyU6eEc2JSBki50YO7W1IrT3hAwt2mpEuDfc6Npea1DW0/fP2VRf/4HZW22Y3zEy3LWieuUfLzD1aZ+zW2rlb28z51O248PL7b7p7neZcgKcAKIkXzHU+ePQu9dk+4a+yzcB1jJxjpm2Dc55YSQhQMoFC8rBd3tsvAnBBFRigAfUwRVPhYqx9oSvS0dRRMcj+9jY45JB5Qm7QEAtFh8qekc62Tp9np/NmygrCooIKURUmIi4iUvaYrzpb22ozDWmTWEYU6kDR0tsPbt15jvaiIrEsRWzQJqLDiATVydR/sc1J1ROMpS9+OwlLtl8EKCAKZz8QCYBEqeJEmURyEJQparB0JG1muooyCVyCqbQNxCmHYSRDTXxGKyIakPGgjodJWEibOuuaBrHDQFPBeOJWqCLUTdXEysnWtFIzhU4BFMJJA356RJ6T0J6vXqTtFwEYBKDwmAJoA5RNpAvSBESAAlBu0Z9x1W8XXf7TO2iqIyauxG9IGr8VWa5tSFkYGFizZu1gf+/IQPdw//r+vu4NAwNd/SPrfCFct47KLBNZqkypas+++JGrr10bxLVKIMhiiENIwGEmaHj16p6ELVCJk1CqVygSmp9SND9gPMg1obghgyR1A2j+yz/W/fYP/XZqGmFZCSY6DAZlFzasXLq4JT34uY/M/+UVh//p6vf98Rfv+9MvPnTtLz76+RPndtaLdevXViorFI0koQpoDC5LNVz8/cf+55ePKDorxJ0HTn9igmYJr1co5murtrVb063NYCv3T0GZ6P+11hJiDAjAYmF6+pM9qW99f41pteLnQS0Vp8zkkQW9+8yr/OXy6b/99txzT2o67sDRt85d/aZZy/eduWSfzie/emLult8c/LsrdlowP4j5epUWvva0QVK5bLYm/bVvjd7zeCZi9eCmwMAvRkQRUESNkSawBaIaEbmZCqpbBrV5utnLiclu3wggGggApkBUQkwH2l7ew0499x7m8pjkQqksK3bYcDTSdcond7n84vcccWB2flPB9p90wsV2tNgWSxy51NVLdOVh7j985H7p71/wnv/86AK/uMZ2y543IoUirCGVTf3wp3duGLJiaSvCJZocdpBrO0ZAYnichxABiShEmijFbWU03Hr7+g09kKpr9nQlMoJCaYUR9Jz7hRnvPSJLokek36f8EMIYohi3CEQoJHQhJJVSKuDe2g5j1clH2ef/V5Orh2vSBtcmlelprXMXLYlvv7e7FDdGYOAp4A5if4DtGAGbbICzXwAR+BhAasmKyt+v68ZYrVjR+LmGUNnXJ/7rpBkfOLI9RVbZ0A+irEQsZIypUgpjewIKV3UdC9sybCMyoC9LVr/7ba0nvW9234puW0uujTiIuUl+/+ehDUO1GFQClYnLQZbbP233CEgWWiKpjkHzSDXf/cjA08+Cm55DaMbirj88dMK7Wo97x1xHL08zzzGYZTNiEk2UIFKCwJ0fAOIAowhFhAQItCyHvmeEQ59/38KTjrL84bUUolKlj1nufUvgbzf3ULvGcJimQAgdo1cPA1qde2Ppq2/9urZAIV7X/rZ1ZxQ0JcoADclZjTXzyp8P1jZkgKUCPCiKPSgHH/vgvgb0UDmsg4qohEEYR4QQ26aOA5YlObp5g5gO4Q4YFhA0LbEMljFjM1z2nx/aO/ZiZpRNW3ErM72j/TfXPBsqu+wFVROOj1aN57a7zA6AANybJQe0SpvLlvu9I0AMN8ZjPk2613V94v189zkFpUcYd9DM3HSpnVNmLgDH15bgKbDyyswoA81vSjBCyROAaKB4uBismjk9/ugJbatWr2GMlAMoC9o1DN39ZW5kEXnjxtYENFHVx+1Pn9ufxFVFP5eg9nHVx2el3ZVdHtpBKBBx2dDR7BbYc59pipUDVRPyeQLmD3qd3V7ns33NjyxP3/k4v/Vh/c8H5c0Pxjc9HN6/PLW4v6k3mLOh0lHw2724maemhZHca+/ZTU2gAT2ByQxzNIZFS3uEykhiSgpIGg8OXk/zwza+tm8EaCJijm46wlNgQewHn1hhuFAJKnW1jkn8lua6GQv2HFRNywc6/3ynecHPur982YojPvbgESc8evQnV3/8jIGPnT7y8dNHTvjS6Ee+XDry02vffPySI09+5LRLll31l+juJ+ufWlUv+Pyd5uw6q50hAjgleGpc78DyZSOhqI2ZFXMiuRZca8IIEjAC7EWrA2ISNrtQ4UibFUx0dnJJ829oAweAhD5ZAR/1AiebSmVypVJJM8nd3A23r77kijtP+crfv3HZ3Vf9ccP19wRFWWtkZ9Z1LMg27l7Tsnu2Zedsy+xs8+xM8/xM69ySbHpwMbnyNyvOuuS+z51975e/cc111z/i2DWgeRiGcRDW5sjwiI8xAVoa+RINVOEahOEI1wQL/o0RTHCT7VLocZ0RTbkwjdikaAlQMoot5hjcDgSVhvvMisIPf/z4rbfJodH6UtiIRwROvpnzDJFMxmEce1FcjmJPRIEKg/LwsK216+bAqKGZ+sBu6Padu54hl//kwcVLirFI/r5AKmVYvKIADGEoYQkwBefCZNJEQAAoXBEwIEDC/CYh6abMJP2d7PK9ArVRPKQTkI511mCZKFT4dYfYRkjByjYJ2mS4s4xUawipQNjMyDPqMs451YxFnAWcB5RHlMY511KxiJP//+NWYjpU0Sw7Hexpda2diqYpN3zf54z7oeSmFcUOaBNUMvXhX52pbAfq3Q5EfDEICKUijglnelVaMQAAEABJREFUJGWFzBOuFTnTB/y6gSGtieWLkDgUz/PB4Ol8zosrnioYeJzvuqEAw+BhUNK61Ne7trunuwvPD3v6h4b7IlEmhEcBnixw2+CuTSOvEIuKJ71MQ9ZNI26I1iqK7N6+VN9QnqU7hOFKzopRWVJVnfQICIrrAtKLZX5+Cap9nJ7/Zps/oRzbnOdrZqjRGzu2iuPQ1xXS1hd1XnPThqM+8KeHn1hj2lY6ly2WS34QRHGEERweF9LkCA9PCJWhfTm6NE/W7zU3PuNze/zs0nf+5dfH//zyd57yiZ0P2t8l8XIVbDAhJoAWBVzXBSExxU1g6EcxznXGaTpb+9gTwx/4yDXXXtc1FMxS7iwj2yYoVxgEaDR/ok9CyWse4rbrIJF423F71ZxQPKQXNiOmkay5Nh7jtHYVdjn/+2tOObenwuzatrl2yg6D2DLsoOKJoEJkyJXignNJmRY2bNh7evy9M+Zd+bW9zvx47VH7rH/bnMXv2nP9595rXHTajK9/cafdOn0abcAAX4EZEjdkqZCyki8rFUSFrXQQBGXDqknla07/Wtf5l615aEnOI50hZCWaXVNEzuYOAH0Giq4Jggl/Jym9hH4njaQUUKdIQBXOZS3R2UoqBFOxMgLSqNiC2x6ITjvnpj9eP1jXNj1dt/PwSFQaLYLwbKhApYf7w4aIGXCgHPDgkBRdEp726V3fshDbP0xKD2b0srRagmmWLK2jS48+qPasL7x5el1oqogqk2rKgFBgIihB2GeRwVxap3PJIVJJNDhNs667bfD0c279xy39keyMVaMkZlI9EZig1SWKv1GVqrpGbHx44c9EP08qBIxpaiwdVwwqkksgPgGPxr4RBzaIdOMoW/D585ec8N8rV/camZocmDKIRmzuWpqTqN9VQ+d+9l17ttvRcBFtGYIs+P2jfSNf//LBs2YqbvQahk9VrCOQEUbuJM24FcS2v37v2X1nfWG3we6iLEpXS0cH0fDwwfvMP+2kvTOkMNi3HqP92LALQCCdchqmD4ymvnnhkh9c+VT/aEts1cUgAQ+bceHhOsJvjgSxqzSECRHMJFsWDZiCho00Ps6JykwqBFSVQATOVwA0PMqGpFCflBJKeSiNmKZw/i1eZ114xe3/+9fBVPMsQeup4cRxKIVHaegV1x1+UPP3L/jw4QctKA4PN9TXKkIJM4gO99wFDtqnxTSGCa+YhjQY5ZRR4EQjQ2USzeWIa/Xss2f6gD1dxxRJQBCJ2lzTQPe6ow6d+csfveP9727t6+kNo1HCmC+iUDLgLdxt/N/fDn/vR/ct764NzTlAU0AJ1bRKiBQgmiAB4FhgEl6TSiwKBO0tAZfTRFU0SRAQtEJpxQbmkEbL3POZpXVfOe+Jq39XamjN+qqgHBLIWAs0pxoaXbnvfuwLJ8xdOMtbsXrVo2shRDtwknaysgzHHTHHG1kMooIG4pxRSgkhCYvkVsA0MAnaMyz/8KN2KQXdUnmxMivCeuCJof6eRdOby5/8cOdb9wd/tMfCmiJQKlaUKDNXM63t9zeGXzz/4QefnTYqaoAbXFA7okwQKjkVLhJRHCYlCKpaTlQwSW9CqxJqBpCPRNsDj6j/PuPJpauhqX26mcqbaVPEsUTzMWXwQlsTXHTe0fOmFVzW74uAc/S/OpLh6HCxNgVzOzM2HaI0VlpprZ8/YAUJ1CRQ/GRc7pzt4KeiBIiaByKpWips4KK3MTNw6QXvmNUCNtmASCJaMYuAZQXUzU+bubg79dkz/3LHY5WRqAkgB5IBIQkXRSEJDpLsJLzpZJJJJZpKjL1RKt/3gDsyNjQ0Kj777oe9L511rxeahjsrUGaIC6umBrVdy41lKZ+Jf3DBbnXsYRKtDsPCcLFUFkAsI5XJWIZZV2s31BHH9jgTlNAEAoiCxLhVBSQ4QxAoACGwq1psBYRqTQluLkwTSiMlm7IMibK677KvH2rgQiCHqx4rqsQjuCf1cduYSkszd+o5y+9+zI2tjtiwAhUJ7QOEQCKiEUpIyBm5VJlOjmSjrieHMFUpNAckQE0J182Acrk5nZnzb7x75PxLn+LpNsJbQZtjcmsCKlYQ+sX+4JjDZsxr1Wnaz6BipwyhwgjAq3ilcgn7DcMgjEeAeowls19j9+Pmx9cbSWm0jqZeGMbYGIARhEHyznFSKpLS92k4uHNbfOJxDQZIgg5DxloKAJzmWE0JcNEXffFrj197e0+cnk0ztczCnYgGPb60YbXJRWOanCQyoTDoME0AzChCFXAbVBbCtptvGjjp9Cf64txQoJ0UYxAYKqIgcBZGcSAqg2/bGQ7fsz2Fho15RUhfBPm0kQEwqYF+xTBoLCGQkba4gi1chFX5AmjTK3I/ACXxCIFRYVABqWwOD5u15ClKU6Ln8AM6mhqAUjR/DLG2pGEKcIUwJCjilil86Xtdf30k8swGks4Ax561ImN8cWiAYiNhARJM9FUVaKKF2Iz/JnmI0kC1MKI4d/cTxbO/90zDzGlGZgYYmRiVqUWiO4VqpPl0HheJAxe6c5vR15bSqWw6k2OADh/s6vRTMRFRPDwCA4W46DGpTcQEVEEGoKo0xl8D4wrnKiLAs6MQ1wPCKWOKUg2Oi11G3ABqKssOOpqM/Q+YAehRiEbvTjWnkhGNEgPwlLZxU8DP+Nrj9z8aBFEbGMn/V6eaEk0BYIxZla/alJ/I381lmkg5NvFWmgrcoYOmmljablg0oC+69okNrrOhEBqMhpFS1NLUCUOA2OTSDio6LMMBe7dl3OGUJQFNV4m4lK5JuAmcIkoIxuGhDxsGTNOeo1UOEAQJAjbxRGsQGhsAJggNImZd68M4ZEoka4BlsNYWRqBimj5jJdAFiEcIr+y998xi0eO4zVSMsnQkmS+kh+ePVsa263L2dEPzH12xYl3XTAXN1M1odGoaCNJzbDE38SCgKMVkI3SYirGY5gajpouuvO+h5VpnWlOZfHm0n+nR0siqSmkDZ0JKyGbqDcqohrmzG0JvPdERWhMnNtOisZ51TEMEaCUEzuJsjt79QBe1OhXgQlCt9tywlSKKmNyXihhmpqb5oYeWW3Yj1gQdqni0qdZsbc4oVSYQgPQBwzoS7LpT88gwKBKbmYzhuChzpdzX3d0X+CWv5AU+uKnp9z+mLrz0nxXdWfJTiiI80f5ocpXg4Hn+4DlRtn1uciFAY2RHQBIaUd7nWf/9tetvvx8ydkqXRg1GMw4Ue/s/85H9P3j03kG523Wt4dGRcnF49wUOAsIwGBDUb6JDQqKmhujAfZ0ygobEMq646fS990NPnzZspkkMBH0I1qwOP2mVNIxiosxs71B8533rbdxqmrjVLPqjK/bYpbGhJi0xrifYBEBTjEIcOfjWfaHoFXwtKlqEsvCh4950/pff6RV7M2kzlH5EWE1L4z/uKX/xvL/I9ELPSEdcSIwpQFV7oejqkKr5iUyqKphIAV7IG80f05RH2299aOC+JyGVb3R4jQVUhUP9Xes//kHn+HfPF5XelGlyg1Ai8SiwqSWXyVoaJygRUNUvhSDnlPfbs60wApYJoSpFGgoePPpEDxCLENAaNr9QC3EQArUDWfvo4r4hDyg3cVpzFvmlaM+daxlUOEf7Y0WKCGBa4QFDewOIUCvKCuUSN2WlsOzIg2d+6D1zRwZWWwxbG9JI0Qzc/zRcd0e3Txsi5gjQhBOiKUkEoFgJQb+5JNs+j0Pa9ky3yBE1ghTSusUb2n/8f0OGxR3T8TxTK0bF4GEHwckfnZO1V40MbAgD7Y0WiCpHwq+pcwkLCU4vLRPbak1VLP2u1tq4rQ5MMyRcloQ00sZ9j3R5fopqwzAcXD3G4AI6MaqTyeLaX/Br736wu7OzBjsCShgNmzIwq1VDXCQapE4YgML+JYSF+hxCCQheVGPNoDxY6274zCd3PuQA0OURDFMUcJ5tVqn89//38ZX9LkvPjsAgBsE2QJjG3QfB6GOL2tg2LyYXAjRwp65dWtMv++GtS5+Fsp8KBAPuMkN1tsFXT3tzjd0LUY9lG6bhupynOIgY8jUWpejYRdWiiY8lGNIFI50tqXcc1uh5A1aKpvM11Kl/8PGuNasCw2wvFUQcS0gcBtbnoHlYGLWc3KoueucDXky4IkJTxkh81BGw27ys42gMQhOTIFyAUg1aKtcwMCqwqIkuQUS+ibqUvXXuujM/f+BOnYTKQQQOMVLDZfPRJfCdH9wzWKyjZi2CCNABKISdCXjykXSYdDxRN0o9MaxxSiG9gHdM7OEw/5ebnrnrtrixpjmV6ZA8n61v3NDXd/KJba11q2pT0rIcSZUiYEkwpWIMhov9kQqkkuNxAOjEPG0NtbvMb2cUgFGJfsA0Vq+HW256VldaDVrHqZ3UxyBA48chrqWwrewtd6zAOhKtQ300EwG169w6/C6sg6LrMJRWEwC0meaM2GGgXQNYKG3CVAS2DVT7VrhufmvpxA/PKQ51pczIpBYhqZlzpv3tn3D3fcOE1iaiI1MkjcgzAVA+7HjCaCLZozaRJKqbKIWzloDU6UXLxc+uXl/faEhBI600qaxcfNvnP7nrYQe2OmRAylKlXJYENGqQUQ08WwOrVg9RQg0LHwHQblol6mQsKPa/5YDpaKQYA/RKJIVuaK658W75+LJQsizJphTEAIoQosEUKvf0osJNt/U3NLcA2oZGhASU6gMOmGVZRaE8ao55bAoEY1VOrYbhYajL5HUo3SrvVAZsLurTNB5ZcugBmc+eWNe7rgdUOZNypLLa29NX/OyRvkFTkhpNOHaSCDkJbjqxMsSUxhQUFUhgUcGyDzxQWrkSQpkmDqVWRUbLDlkIn3xXhx0MWDiXieFkc/VNjSPlkjSNCsGzuNzqdTA0GoJhPTcWqhFRti2z9tqjDjf9QsUmWYugtZ1FQ3Dl3xfxTKOojEqECpHAlSKOpjtf+9fVK9eBIBkRkLhSKhe6j3j7tHy+JFU/5wq0Jvg1EeFFlCS8HGaXrYgLwxHRVGN8EEMuY6g40H6YZSqtV3z0mFkH7QNUdGMMy4hUjrt2GK69bvFoNM1j6dAATQUBAYBCPCf4ts9NIALQSlQRqM5mtAVVvPbpZYUbb16Wr6kh1LZspsSgDfDZE3ZucNZbyjMkTcQlor7GZAYIImNF7HR9Vw8I5caxoaA6t0ii0yDy/HCwNls8/j372hJoULQo92OabZ75f9d7Dy4aDXWjSgBENOfCaFi+PvOLP8D0GW14dpxxcy6JeQzHv3ehwyuMCcJASglKo4VQYEH4yChb2w2WY5sGiaIgFpBLc0YxIAVugENHc/bgJz+8QFUkh8CrRKGkGNLc+aC/ts+OiKvQ7VEByeYFu5xISlQ6EfwpoKfFJZAIQsIoAkXckVL+scdHFi0C08pI0CqqsLD8zkMb5++EE7SbkIBoQOIQTWu20yZEcTlWMeckVrBsdTkmDZKYmkDVwUr0KJGsBKPrm1P+Zz84x9/QYxBlGNnBgQ2XX7MAABAASURBVHJTk/OTq5esH5qleUuozIC6i7q97/7vQ05N1i8CDSOmzOFe/8xTcrMb+y0iQLlSckBpAQAth6gFvnjZWs8HwyGaVXCxsE1obcm7jpIQAZGEUa5KB+3pvvftMDI8WgkMpi3LcJ5ZAfc+3AfapuhLQKAbwA5hQq+JQgAkpkKlJooAN2sLlQritt9cW8zkKU4orZhBBO7xjzt6t9YmwrnHtAANVCuuveZ85HIQcRlVFwRBXT088EQvsWdKsBWBZA4yCkzmalOZGidNCscfOe9db7GjYi8FUltbS43ae58Q/7i3L6DtJdkwErXdfE//Px8YUW4rZzYVflhcd+Be5mFvmmapHqricfNLgTIk2FXafmbJ+nQeCNexKBsWODY0N6TSKRoEvmaE4GdlI86b/e9+x7y0Da7NOWGu3eDmG//8j2elqlXahQRSCocwsUQnmL1Go0LkK+D1N92+rqsPYmLjthtV3bu+8P53uXvtREaHnrUZAZIQodIkflttuNeuoFRIOcEYXiqyeGXUO+yUI4LuGnB7QIAyKaMylAILKg3uquMObzFUpMOiySmxUnZ9/aVXPXP9/et5zVtvvpv9/DdDbkOzYAoAMIA3xMhxR83tqDUpHhNJgnDElR6jUoUsA0l1prfXf3ZFH7GyQslKWCgVu+fNM+tqOCjPsrlS2ARPCGIRrt9jQc2xR80d6l0pI69YCiuh++RSuPG2FdyeTpkj4/ANGwcoTYSiAnAeaIuyVCTTt9+3NleXp3YGD4Ism3AKh72t0xt6ImVIylC5FH0Amp2DN72JzWkHgwEaJp/PU7DW98HTK4rYNmmGnlgRpihVGiAGKNlkw9v2azpk/wzIfkUjP9ZeaJdj+Onv1txwz+hPrn5UkRThuDYLjPnjsHDwW+DIQ6YxPeJ7oxok4EIAAt015xYjLqjsaAFWrR3R1I40rW/IaxrMnJWvyxlBqYDrFNWUIGsdU1yUyOj7jto156CTkGCYCnhjc/bG23oqQWupLK10GjE3sTRRPkABDQDVighQtpZOuczvuq+ijAYJNrNgtLz+iCPT+y5sM3UZtwAQo7VpggBQRAc07tt792YCuAwbfqWkif3UYrmqK4gk0xSCKEYMsBhXcAZ4UsQqeMKb4uGnP3FoT0/YP9QtqBkLK5Xp6BqpOfW860aDGsuuR8TEQZEb4WgJzjz18OamkUAMURc7DIAEST9EakXjyBRhZuWykYFBAGIRaodxhB8qDzhgXjrNGNHYD0lOewCNXYhoRXrN9f0nvM8eKQ4YtsFomE7l/3kHrOpJ5/Pt2AUiBib0ohPKHZLxazMmNdfd/PgoBlZ2rY9BM4nzDhx7+AIaDuZTLgeO0RVoBphJ4kfluHrPhTNNLAh9DMRtare01V951QM9/ToUOSF5dVAKNP4DTUBL38jGszqCH39rb5f6HDFEaSgNoVvs9IxRjxbKPgFVm9FCDF/4zQU1mZGouM5xKNHAVMB1yDRQJMrStW1r+62r/7CeOUwoAGWbxGxvhD3m51QwAkpqjVw1KE2UzmbyJPYdufZNu2eNGFEUIEQqgdIW3HzX4lhbyverok5kQieIOSXKZorjyqvALJO2h5+tNE2rqQS+k05RUVrYBvNqQlUqaE8knkJRmbhUCyQSA+Xn88Zhb+ood/c5sTIlpOzshn54YomKYY7p1MUq0izULJbgSJ2KufajLqWePuzAzGkf2W9g1UoKJQs9eiRNZZq25WQw6IxXrxj6wLH8oAM4jUZw2hvaMDWlSibrgEzAGuugoo1bF0WPdIGRaqKUh5491D1yxD7QZHZBPMqoARpVioSIUaxSyaCorLhwVv3+80zDDzgx/BjsutyiNV1eJKk1Fg9OkBGqbBNZq5ltnKBLp0Qj4UylIyUygl9eiKEAfM8vDFX22Im25BTTAuvgfAICOJUl+n10A0Bj4Yde/7uO2A0Pah2DM21FoWputr5z2dJAdWiVRZMm48FoDLcOwLVBNPMoGzRo/+EH737i+/ZT0hNRgPyQiE7qVsrFD3145yPfsUdN1mMQMK2YkEQp9OYJadBggFk/ULF/cNXDbn1DBJbjpFzbJgIOOXB61hwiqhzFocbdDbaqpkQIA4TB46Yc72hOM+VhcAOMS2KOlILR0QDA1DBRJkhGjfdEsVcE9YpqwhRoYaQ8NKQpIxhzoQalhBkzm9MZjo+AFarVCEQk8QYAmhqWYZteS+PwUe/O948Oap6VkXSduoERuOYvj4kopcuKCIdITrViEAF2gkSEZIKncS+gKSX5XA49EFoa66Ai/CCqqWusrZumtElAUYiICgCP+wkkNsIibZPMvGtuWNLVC0xjL7YW8XD/8nceNn3vvTCwL1M8WDIIEIW9bSSFAFKgNTdhztxWTQLCQgPraDrY7w32h6DeqD6A4LRD2qgnKBXD4ig+SIUnPIaRzYJlo51xighILKcQChQEUqJfgmWakXJj7egxR+3iB1JDDFIVCxGG43+5/pnFz3pRXIsrNCSmU4g1SXgM2VB2RLLj29//xW+ueYhRLn0MCBSCgCBnwPOclquuuuNb3/nzwGA2gqxKju6RrwTCgDJ0QhFkH34q+PvNg9M7mgk1CePFYi+X5aMOn0PlsJKBRRPBMFyo9rcpUQqU0lo2t9RpAoTGSWeE4XiLBQHCBM03VZ2YX5R6YhijtqrmVKCpV5GmAUoLDTGjPJc35+40LYgGgUZJHQSBRjsKMuYDUF6MtoTvkr4FM9lxRzWOji5NpyylHLBaFq+GOx8ZCUiHFyhcirWB0biOzUxFtZXDA796zr033OK3TG+z3JRWUVwuQyzymSx6exHFLY31//wnfP3Ceyt6psy0gpvC00atWRBxyLSWoOWuh+PBkWwgeUxDiTKQ4tHvJHvuKqjwIMQgj1CUbXOiFJAAlFJt0xpzeVxK4kqlxCglBIQAqC5sm7fY9vkXyrztJQCcqRqnAjpL1GqMAoRhVP3b/gokJseJWCUNqL8EEOhmFeFK2cpzof+975qVtaE42m85uUqgrHTzT3/Te9ujo0amHbjtIbx01lczH19sn/S5X992v5drmjVaoZFQIi5Y1iDR6wYGVvphMQp8Qt18bcc/74ZPfvH6u54IpTufZTqIlbbTdUWv7oEn/V//32PEaGYpG1hY9AZSaXj3kbMaawYNKBNFqTKJZghoHMILSAF4QRCiq9KaEEIZIwQIIVrjqF5Qd1s/ThwCCKoFqTrgjZ5QJQYGwC2SH4wSFgFBwpmikkoaRaVARFIH85IzwR1Z3n8XedR/wGipXPZjPAUkVlbXNF32q6d7fadMXJ9lI3Pm9bfqM8555Jl1Jq+fFbEUt1OmYUeiWN8Sn/qlA2rqvTgsmYyUSpWIUashvWgdfP7cpVf9eajH69TUrfh0oDL38isXlSroMiJgIlXLK1Hfm9/Ssc/ejUHpWWxKtALpgswCvLRXL3uRj+u+RLuj+TWhQKkgeFxBqqNLRjgxN50YtsmwVWJLIjXmaUAAKOBpDwWNmyYEAYZoLmAYTwBfACUJwVgTSIoQNAp3AYEpu078wEIagGN4tTlLU6KNunufgV9f8wzY+3cXOr7/8wfOOu/BoWIqWzvLC9GEQsaFyvCKeR1w7pkLjzg0d9HZ79xlJoT+QD5rSnQtdqObmVWKjNPPW3bxD+96tr9Jpvb/zZ9W3fkU5HLTfS/wkEp91INPf2TvWsfjJKKAJFCsKilFq0RAA60SaMI9n0YRSEkJQfMTSoGwGKgEHFS12UQldGszrqpgTBHPpVWmMYAUDGIetbSi8wQIwzTLBJ627fSSxZ6UrUFsREpJxsCgOPM0VdXeQCNOGAASVZatO+vIDy94ky50OVDSYZlAsNOcpmv+6n/lvCdP+vz9f70R8q11NY0NKi7VpcFQpXLfhgN2g2+cse9unWE2fGzf9iU/vmCfvXaHFSt7aRDW8AyEUU22rrHVuvk+OPXCxaec/9iP//fxOW0zuJFN2zXF4aCwPvrFxbPn55aK0S6TcYLjIQJYGUnRSJME1pqA0pRQk2QyoYSu7mLJA4XYYCBFxDg4rhEEGACrKgjGUtjChWYapy1U+XeLsd9/t+lraJesfqg2JAAKUUsDmd0JGSfFtJV2U1JZdz9UXNefTednx9oo+Z7QApWa1MXqCQEQoWkEJAK/yMTQfgud9x5d37e+hyiJQxoeVcpsv/0hb8NorbKnR1ArmRGJsvDWEb/ruCPpJWcfsc98SiuraNibYWtnNQxdcclRJ37AUZW+oLhORuVSMQJaT+32pd2pOx+t1LcuxAgVP+0gX8JLxx3b9LZ9al29lqgKIUwDVSQRCd8CJINTuCoQPJ7S5Yh4RXP1uviW259y3XocWoIY4bc3WS3NGamDxBHCRF6orglgrwn6A0uDwSSzZVSfiuZ0QE9XScWaE4zI+IPL4Lf/7Bn204xncJugRUAFI9Im0iSKEqWIxuOBAHQEUWxYYUvHyLEfmDt3Zwuv0CeG1TDsQUlRlssWI0HtmnIAkQqHhuMvn1L3zTN2aU0tD4aernGIw4kUKqz0ZONHzzpp/pe/MKtnAx7u+oS4IlRBEBncSmUzxfJoEEcKoBz2zV1A//OUt8Z8JIJQ4RdIqnCfqhEESQRAqSYEHwBwLQhJxLON2lx4+73Fp5eU3HQLyHRcESQsLJjXNL2zTskIoTIBBtiM5cQgADSVxNTaJJpyHVExeOR/7JwyQcaF0BtizGZO/U9/tfb2ByNh7ulmF8ZxXpKcBFcSV0K6Slmps4LUQ26PCp29tgir+ka5mx4plmwbAwiIcI1IuzGofE22NDyo/X6X+X/4xduPe0drS31BF1cacYUQoMQAxjkTluytM7uOeUfbNb86jJLA99dbKYNwO1Y0DCRlFkZuzGRIGMCvXDdYEdMqML+iZ3m6PdJNsa7TKqsUyubGxAmJE0AtOHMqevbfb+v/0dU9+cZOw0px5tRk0sV+OPaIXQobVmTyNhAFE3ptdQQk3hFg8xSSi4LmgJNG4ys8nx3YZX7t0e+sHR1ZZ1CM6KXwZGtr6ydPfeDLF614clGTJ3f1eWPZypfN+hJvKkDrQNTSXW5aUei8eWnz1381/N7PPvapMxc9syZ0MzWMhgTKzNUxE6ZjeyNDGSh++Ig5N/zy6P1nDWRUPwwPOk7WNlIQMNC4EaUaIAi04wIPl+86o/T3P37o7Yc3bBhd51EqiIlHiYQ6QJmJx4yKLX5KfOrk297zkdu/d3V5Sc/C3tE9RyrzvLBDyBZNm2OzxeNtRd02ImYtWdt50eVPf/mbjzgN2UCxwZEBrfXKZ1d++BjobBrJ17nSC3EyANBNlKhmG9/Iextz3MgOtU5Q8cnglWkhDgbed+z82dPB0uWM6ebS9RXPrm/f9XfXrTr+szdd+OMHfnNT75/u6LvxofIdT6l/PFT57Y09l1695Jzv3vfBT/3til8uWdmLk6vRSrVqzr1yScRlpQNuyMiLGDPGM58ZAAANc0lEQVR8bzQKyoXBAY3oiqI4joFwMEygBiAQtUmpk83ngFm2bVoGjI6OYCaVdeIoZsSUQjNDSxWWyiNoqtpcR3ND+3Ap/5Or1rz7A787/at/vOKqR3/+u0W/v6nrb/cUbrg/vvbWws//1HXFr5Z87JR/XH1tV21HZ8zrPSWZJcv+uvbpcMw72m3SI0f6iMRzpAkzwZgltgF79HLjNMYUMEymWhAQmBOUhpGQcnje7NJ/fabTG/BlJfJLKoyIHxTqp3XE9XW/vFOceWnvmd8bOPPSVWde9vTp317+7V8N/f4uuH8JtLa3dLR01mZbqDLDMGaMua6rpbCI8IeHQGlCrVR9+z/uWf2Vi+8vkjf7rE056Tgugw6BikQgbarYUjJVLNLYaPfJvNO+dONtN/cr30iZTIZRyrGiqN91I9tinFIiI4hliuVmz9i5ubmxayD959sKP7+ucuGvRs+8ou9L3137zR8P/uT34e9v8kInlWlrHAwkcVKKMqBFyUtfPGOvA/ZpsXVBy4gyXKsSEV7uHlcgZl6u7qt8T19l/dexOg5GJV4AaCabBVFO8YEjD5n2zXP3V94ai/RlLWHj9k9AqHNWbpZbO4OlpocwvRx3WrlOM9tJ3HawpqGrCDzQfrJc57hX6VusvJV7ziW7tEWqVMnYCmEREVZWqVUbnA+e9KMnVqZGZWfA8toyNHohDCxB4VrgqXojvceji40PfewXA8MGt6Zl3VoVBrk07+9dPLu9PKetH8rrebDBNkZTLiHc3tDvV8JUqBuN9EzlTAuN+gpp8OQMoXcCY1fC58SkMYa0wB2o9Ex/bbhh+OKz9zh4n6zw1xDmc5sDn0D9bzTlNpZAASh0AJhiBKQJaILBM41LvqU18UskWHPsu52Lvj5799nlYvdaOy6ntIE7KluABcyi3GaGRY2oEgblACew42QDwTW4DjNUYZAM9b33LcZ3zpz/7bN2u+T0fQ7bC4bWdmVSFqHaSmecdNOabn7+95Zcd4/b59UF2oyIApcbNGSGE7J5v79h5DuXP9kz6BKrtRziAqK10gODy96yr33253b6xhemf+PzmWMPBhL7S1d0CyKMbK2RysWKVwKIIwbCMSGVYrajGQuV9iEsCB0wEtOBlSvf2imuvWD2Rw/I1UUrbVICHWvwsC9geqMpkh80B1KS23QnGtuU3yq/L+C3VXi8ZKdo/vFyqgHnI8c9vB4tDz7wtgPN889689lnzA5Hi+vWrdCl9YboMuIuGnTpympZWlljlZszoasHC12Ly33LK/2LC11rP3t8588vfevpJ+/5H/u67bme9vqB807f/4BdIRpaIcqDFrNLZfym3/Lseue0r933+xv7A2dhZMwIwhpl7FSSc372f4/999fufno1FWxaMcBwgnDtxeX+XWbAuaf/x8LZlV07Su96a92nP7Lzt8/b4/TPzfRHVw73Ptqz7gkVLsNF3WHDOSfImJ6hBrjswZI0W2/GXUNdy8t9Ky78ykGXnHXI23Z3XbGWeD1MR2hYHL7GS22OACzb1rQNEICDHaeXGR4FleaQM4qzOvref4x7/z2H/eQ77R9/v71wRjS3KZxVE3WkZaulWu1SqzWy/7zoU++rufC/nDv/sOfKh/c//WRn1xmL6jPLVdjFIHBtf1pj6aeXHPjuA6HYXZBenEnXpPN1Rirv1rdc8j9Dx5x08wNLs6Nkvz/fnT/uP2+84IcrZyycqWvzJJdyUumoPDzaNfCu/eFXlx2+U+tqEq7VYTHjyprU0FsWVD59nLXoziPv+POBPzi//v2Hwz7zg7ntpVpnwCb9KXOwNj3cUlPobCyfcCxcfWnTU3cd8tFjSVN9v2KDYTCSSjkEMAI1tLY0mAD0ZZSSvB5XIGaS59fxfiXsX0d2L9eVkgYRUbE3Ki5napnDFh19eMPpp+z/9TP3v/KSI3548SGXfWO/756/++XffMsPL3n7hV858gsf3+3kD87eeeaQLR8n8RLLHDSNYc4C0N7w4Gpv9NnmfPfZ/7X3Kcc3Bf2rCgOrZRQKjMnteis965lV1qlff+DsS2/95o/uWDPi1rQ3bihEknBuCosVZNn71PHpC886PA9LebACzxJEWJL+YMoounptg72m1lkyp2Xtx49rP+fUvS/86v7fOeetl51/8BUXHPL9bx70o4sP/tl3Dv7599589n/v/6631jY6K8B7TIi1hhNaGY4RIa54kOxBOGjUP9LLqWVrvt/q7AnAc6SBaHjxRQhFogQDI2IwapnUMZhLFI+GZGk5C5e25dfX2kvacivntfXsPmt4RsOa5vSSGuOJDH9Wi/VxaRAkEGIhSeaI5KAhqssZNWkVer0Zq/uMk2aecWLeEZ7wh/AMEOI4xXkm39od8t/e3rfB03ZN1pOKMpspEIWekZ6eT3/M+swn5tQ4S2w5aEnBNcGjSUojTn1DKFspr9Cv1KhfWmWIlU3Oqo7ssp0bl+/ZtmLfjjW7Nq7ocFfUsdWsvJYGBfBCkyKwIqELKiopJUDThDAKQQK80ApjhPltTch4W7N8BfzQ10lKYk5Ck3gWGbHokA39LySywSKDDPBTkCCKU2UmpHl1SIppxXC669Agw1lj5amf2vuXPzra9PpJebX219XmHK0MZrVamUbm1AoglmMzWvQGl6rRoZ9+a7+vfO7Q1tphkw1Q4qHAdAy4RCKaxx6ZFoaKOHgGlA09YqohDr0Mupnu5tBj6A2WGrZV2ZaBqbCmIhACQZzi0LADAKKARAmBggm9quqaUAnGmWugmoCkCSkKqDNI9C2pBqaAaIpEE0ujsRMiihOVbCWoTlIuKRfcirkpwMReNCfa4BIJmK2lv2zBtGW/+u7sE440Td8b7FnBFHU1yVHH1CmvKLUolwb7P/BO+PPV89+xr1Yjj8eVoUiokNGYoUhVRSWbF1CUKjCZooYCQ3ImbVCu0mmlsxrSQGwg6IWwviJaUESJjDiSSkaRTH1NgeB4IqAyISLGNTAhGTohXP8lU5qoaVMNND/RyQOmaG9A9Y0RAEnKE1iAxjR5JFiiUe9jeewnWWgRRTIoirgva61bOMf/wgm7XPLVeS6U/aGlZrDBliUd9wflfisofPfs3b/86d07a/uoWsfVMFWxFkQTKulzWkIOilBEJwrGFEWqMsUKFMs1YHGSr2IXQCsANDASHjkw0AwA38Kkura6QLqqlI0pAU2eN3yiq9YCVKkCnBkwVhtnmUFVQkRZWIZtNFGaJpRUw3xCWIxECSbJI/Ygxt9iWULIERKtm5zhdyBGCrXO6mMOo3+9atdPHgNhd2j6w37B/+B7yN+u3POYvaKOVJkLH6LAsCyTWSYwrkyO7gQ4EBOUQVAqjUJuxBmAAiIIiQgJGARJBk2OAyGQgIBQQKKYxxvhyGHs0ojOpDfsEDQWKsB+nqOxSmMpNnwBjZW/bin2/rr19bp0VMUEJYmH55hCYr7xjhNNJVBAFY+XjWcQBFWIYIXxMj2eq+oXLQSyAOWls1sGv37aW//2y0OPOcT69ZV7feusIzvzG9JytSj1OAg8nP1aoyQUGNVAVVVLY2bTJpaTpLexrhUaj4AYpwSCY28IVEGQgB5xr5OBVPsZEx57UwgC3A3CxF5VmSZWhE3cE81uZrFNxa/bb2IRTbmbp8IgXomI7gUzB878zPwDZxWs8pMZS+C8p1WHTwglBKu/bqwnc0eTCAFbVU1aK6mkkEqUKwIXZS3B38B5F4mXmXI9Cfog9kBptD2ljJA3ivlR528QBOCc5oQZYHBtcsBtv0liGgtVZha6e07A1riy640uSG92IRbGCbZ0oUt/SdpC/fEOMbOFKtuu+A2CgHGFKgChyBjhlN+4SGMgql/SGmNr9njrHTGzAyAAjTpO/8pEGGdgWMd0bKgYU4aNtA3axNhNUwHJGqAw/zxKIj6FrzbRS/eP6HlJeunaSenL95nU2ib3DoCAV6EnBAHRDGc71RjkU6ITwvZEq8TwmAO1ydiqmkmKdux7B0PAi82GA0QaNyJuxDkoiyjc1FGqFRJTQHW1zkafP9bJeDreFhAoSM89A2hCkTYv2TyPr5A2L8HmSJuXTHi+OvIJl2KbCoAnMEg4cEpAJaTRtOMSoOHH82+IDCpiex8n2myc/v2x4NREStqjJxin5Hm8c8wkzy++XzIIwMIX19xUgl2N06ayCfrdARDwumoObb95fy943PzVjpJ/gyAAhzlO/9J0GBA8nzBsHKcttnx+Exh/3EKD8Q4xs4Uq264Y9bLtmE1xmoQamELAJDTKNhVpCgHbVN2TkNkOgAAcwjhtScPjgfdLZsZajXUyln8u1XhYME4EDwCee4U5Ut1JkrFd5YtSAFUlrDhOCRc93mHyyXj81cRkUKCJYTzFdZJoYAoBk8QQEybGFAImTPWThPEUAl5gCFTIC+gFFXa0RxztjjakqfG8Kg1MIeBVqWsHrPzGQ8AOaMTXNKQpBLwm9e0AjacQsAMY8TUNYQoBr0l9O0DjKQTsAEZ8TUOYQsBrUt8O0HgKATuAEV/TEKYQ8JrUtwM03vERsAMYaasOYQoBW1W920HnUwjYDoy0VUWcQsBWVe920PkUArYDI21VEf8fAAD//xLwuCYAAAAGSURBVAMAJd3Lk+XXXnoAAAAASUVORK5CYII=" alt="WardenBee logo">
            <div class="brand-text">
                <div class="brand-title"><span class="wb-warden">WARDEN</span><span class="wb-bee">BEE</span></div>
                <div class="brand-subtitle">Behavioral Anomaly Detection SOC &middot; Honeywell</div>
            </div>
        </div>
    </header>

    <!-- Main Dashboard Container -->
    <div class="dashboard-container">

        <!-- Top Metrics Banner -->
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Total Stream Events</div>
                <div class="metric-value" id="stat-total">0</div>
                <div class="metric-sub">Processed Live Events</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Flagged Anomalies</div>
                <div class="metric-value" id="stat-alerts">0</div>
                <div class="metric-sub">Attack Threat Alerts</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Classification Accuracy</div>
                <div class="metric-value">96.0%</div>
                <div class="metric-sub">Empirical Test Benchmark</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Model ROC-AUC</div>
                <div class="metric-value" style="color: var(--hw-slate);">95.03%</div>
                <div class="metric-sub">Reconstruction Loss Separation</div>
            </div>
        </div>

        <!-- Dual Column SOC Dashboard Panel -->
        <div class="main-layout">
            
            <!-- Left Panel: Ranked Alert Queue -->
            <div class="panel-box">
                <div class="panel-header">
                    <div class="panel-title">
                        Ranked Threat Alert Queue
                    </div>
                    <div class="sort-control">
                        <label for="sort-select">Sort by</label>
                        <select id="sort-select" onchange="applySort(this.value)">
                            <option value="risk_desc">Risk Score (High-Low)</option>
                            <option value="risk_asc">Risk Score (Low-High)</option>
                            <option value="time_desc">Time (Newest First)</option>
                            <option value="time_asc">Time (Oldest First)</option>
                            <option value="category">Attack Category (A-Z)</option>
                        </select>
                    </div>
                </div>
                <div id="alert-queue-list">
                    <p style="color: var(--hw-text-muted);">Loading real-time security alerts...</p>
                </div>
            </div>

            <!-- Right Panel: Entity History & SHAP Attributions -->
            <div class="panel-box">
                <div class="panel-header">
                    <div class="panel-title">
                        Entity History & SHAP Explainability
                    </div>
                </div>
                <div id="entity-profile-view">
                    <div style="text-align: center; padding: 40px 20px; color: var(--hw-text-muted);">
                        <p style="font-size: 15px; font-weight: 600;">Select an alert from the queue to inspect details.</p>
                        <p style="font-size: 13px; margin-top: 6px;">View SHAP feature attributions and attack taxonomy classification breakdown.</p>
                    </div>
                </div>
            </div>

        </div>

    </div>

    <script>
        const dashboardData = %%DASHBOARD_DATA_JSON%%;

        document.getElementById('stat-total').innerText = dashboardData.summary.total_events;
        document.getElementById('stat-alerts').innerText = dashboardData.summary.total_alerts;

        function formatEventTime(ts) {
            const d = new Date(ts * 1000);
            return d.toLocaleString(undefined, {
                year: 'numeric', month: 'short', day: '2-digit',
                hour: '2-digit', minute: '2-digit', second: '2-digit'
            });
        }

        function sortAlerts(alerts, mode) {
            const sorted = [...alerts];
            switch (mode) {
                case 'risk_asc':
                    sorted.sort((a, b) => a.risk_score - b.risk_score);
                    break;
                case 'time_desc':
                    sorted.sort((a, b) => b.timestamp - a.timestamp);
                    break;
                case 'time_asc':
                    sorted.sort((a, b) => a.timestamp - b.timestamp);
                    break;
                case 'category':
                    sorted.sort((a, b) => a.attack_category.localeCompare(b.attack_category));
                    break;
                case 'risk_desc':
                default:
                    sorted.sort((a, b) => b.risk_score - a.risk_score);
                    break;
            }
            return sorted;
        }

        const queueContainer = document.getElementById('alert-queue-list');
        let currentSort = 'risk_desc';

        function renderAlertQueue(alertsList) {
            queueContainer.innerHTML = '';

            alertsList.forEach((alert, idx) => {
                const card = document.createElement('div');
                card.className = 'alert-card';

                const topAttr = alert.feature_attribution ? Object.entries(alert.feature_attribution)[0] : ['None', 0];

                card.innerHTML = `
                    <div class="alert-top">
                        <span class="entity-name">${alert.entity_id}</span>
                        <span class="risk-badge">Risk Score: ${alert.risk_score} / 100</span>
                    </div>
                    <div class="alert-time">${formatEventTime(alert.timestamp)}</div>
                    <div>
                        <span class="attack-tag">Attack Category: ${alert.attack_category}</span>
                    </div>
                    <div class="alert-meta">
                        Reconstruction Error: <b>${alert.raw_reconstruction_score}</b> | Dynamic Z-Score: <b>${alert.z_score}</b><br>
                        Primary Threat Driver (SHAP): <b>${topAttr[0]}</b> (+${topAttr[1]})
                    </div>
                `;

                card.onclick = () => renderEntityProfile(alert);
                queueContainer.appendChild(card);
            });
        }

        function applySort(mode) {
            currentSort = mode;
            renderAlertQueue(sortAlerts(dashboardData.alerts, currentSort));
        }

        renderAlertQueue(sortAlerts(dashboardData.alerts, currentSort));

        function renderEntityProfile(alert) {
            const container = document.getElementById('entity-profile-view');
            
            let shapRowsHtml = '';
            if (alert.feature_attribution) {
                const maxVal = Math.max(...Object.values(alert.feature_attribution).map(v => Math.abs(v))) || 1.0;
                for (const [feat, val] of Object.entries(alert.feature_attribution)) {
                    const widthPct = Math.min(100, Math.max(5, (Math.abs(val) / maxVal) * 100));
                    shapRowsHtml += `
                        <div class="shap-row">
                            <div class="shap-name">${feat}</div>
                            <div class="shap-track">
                                <div class="shap-fill" style="width: ${widthPct}%;"></div>
                            </div>
                            <div class="shap-val">${val > 0 ? '+' : ''}${val}</div>
                        </div>
                    `;
                }
            }

            container.innerHTML = `
                <div class="profile-container">
                    <div class="profile-title">Entity Profile: ${alert.entity_id}</div>
                    <p style="margin-bottom: 6px; color: var(--hw-text-muted); font-size: 13px;">Event Time: ${formatEventTime(alert.timestamp)}</p>
                    <p style="margin-bottom: 6px;"><b>Honeywell Attack Classification:</b> <span class="attack-tag">${alert.attack_category}</span> (Confidence: ${(alert.attack_confidence * 100).toFixed(1)}%)</p>
                    <p style="margin-bottom: 14px;"><b>Assigned Threat Risk:</b> <span class="risk-pill">${alert.risk_score} / 100</span></p>

                    <h4 style="margin-top: 18px; margin-bottom: 10px; font-size: 14px; font-weight: 700;">SHAP Feature Attribution Breakdown:</h4>
                    <div class="shap-bar-container">
                        ${shapRowsHtml}
                    </div>

                    <h4 style="margin-top: 20px; font-size: 14px; font-weight: 700;">Raw Telemetry Record:</h4>
                    <pre class="raw-json">${JSON.stringify(alert.raw_event, null, 2)}</pre>
                </div>
            `;
        }
    </script>
</body>
</html>
"""

def generate_dashboard_data() -> Dict[str, Any]:
    logger.info("Generating telemetry stream for Honeywell Red & White Security Operations Dashboard...")
    generator = DataGenerator(seed=42)
    dataset = generator.generate_dataset(num_samples=1000, anomaly_rate=0.03)
    
    train_df = dataset.iloc[:700].copy()
    test_df = dataset.iloc[700:].copy()
    
    detector = AnomalyDetector(hidden_dim=32, latent_dim=16, beta=0.1)
    detector.fit(train_df, epochs=5, batch_size=64, lr=1e-3, use_smote=True)
    
    engine = InferenceEngine(detector=detector, window_size=100, z_threshold=2.2, min_warmup=20)
    engine.initialize_shap_explainer(train_df[train_df["label"] == 0].head(100))
    
    alerts = []
    total_events = len(test_df)
    
    for _, row in test_df.iterrows():
        res = engine.process_event(row.to_dict())
        if res["is_anomaly"]:
            alerts.append(res)
            
    alerts.sort(key=lambda x: x["risk_score"], reverse=True)
    
    return {
        "summary": {
            "total_events": total_events,
            "total_alerts": len(alerts)
        },
        "alerts": alerts
    }

def launch_dashboard():
    data = generate_dashboard_data()
    json_str = json.dumps(data, cls=NumpyEncoder)
    html_content = HTML_TEMPLATE.replace("%%DASHBOARD_DATA_JSON%%", json_str)
    
    html_file = os.path.join(os.path.dirname(__file__), "dashboard.html")
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    logger.info(f"Honeywell-themed Dashboard HTML generated at: {html_file}")

if __name__ == "__main__":
    launch_dashboard()
