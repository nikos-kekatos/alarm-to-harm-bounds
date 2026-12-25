#!/usr/bin/env python3
"""IEEE 33-bus feeder data used by code/feeder/plant.py.

The connectivity is the standard IEEE
33-bus test system of Baran and Wu: a main feeder 1..18 with three laterals
rooted at buses 2, 3 and 6, and five normally-open tie switches.  Segment
ratings are derived from the base-case flows (HEADROOM times the flow), not
from a published data set.
"""

# --- IEEE 33-bus connectivity (Baran & Wu) -----------------------------------
MAIN = [(i, i + 1) for i in range(1, 18)]                      # 1-2 ... 17-18
LAT_A = [(2, 19), (19, 20), (20, 21), (21, 22)]
LAT_B = [(3, 23), (23, 24), (24, 25)]
LAT_C = [(6, 26), (26, 27), (27, 28), (28, 29), (29, 30),
         (30, 31), (31, 32), (32, 33)]
BRANCHES = MAIN + LAT_A + LAT_B + LAT_C
TIES = [(8, 21), (9, 15), (12, 22), (18, 33), (25, 29)]        # normally open

B = lambda i: f"bus_{i}"

# --- DER placement (illustrative) --------------------------------------------
DER_BUSES = [7, 10, 14, 16, 18, 24, 25, 30, 31, 32, 33, 21, 22]
DERS = {f"der_{b}": B(b) for b in DER_BUSES}

# --- segment ratings, kW (illustrative; see provenance note) ------------------
# Published Baran--Wu load profile (kW per bus, 1-indexed) and the base-case
# branch flows a power-flow solution gives on it. Ratings are derived from the
# flows rather than assigned by hand: a rating below the base-case flow makes
# the feeder violate its own limits with no DER dispatched at all.
BUS_LOAD_KW = {2: 100.0, 3: 90.0, 4: 120.0, 5: 60.0, 6: 60.0, 7: 200.0, 8: 200.0, 9: 60.0, 10: 60.0, 11: 45.0, 12: 60.0, 13: 60.0, 14: 120.0, 15: 60.0, 16: 60.0, 17: 60.0, 18: 90.0, 19: 90.0, 20: 90.0, 21: 90.0, 22: 90.0, 23: 90.0, 24: 420.0, 25: 420.0, 26: 60.0, 27: 60.0, 28: 60.0, 29: 120.0, 30: 200.0, 31: 150.0, 32: 210.0, 33: 60.0}

BASE_FLOW_KW = {'1-2': 3917.7, '2-3': 3444.3, '3-4': 2362.9, '4-5': 2223.0, '5-6': 2144.3, '6-7': 1095.3, '7-8': 893.4, '8-9': 688.5, '9-10': 624.3, '10-11': 560.8, '11-12': 515.2, '12-13': 454.3, '13-14': 391.7, '14-15': 270.9, '15-16': 210.6, '16-17': 150.3, '17-18': 90.1, '2-19': 361.1, '19-20': 271.0, '20-21': 180.1, '21-22': 90.0, '3-23': 939.6, '23-24': 846.4, '24-25': 421.3, '6-26': 950.8, '26-27': 888.2, '27-28': 824.8, '28-29': 753.5, '29-30': 625.7, '30-31': 421.8, '31-32': 270.2, '32-33': 60.0, '8-21': 0.0, '9-15': 0.0, '12-22': 0.0, '18-33': 0.0, '25-29': 0.0}

HEADROOM = 1.6            # rating = HEADROOM x base-case flow
