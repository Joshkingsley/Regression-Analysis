from datetime import datetime, timedelta
from dukascopy_python import fetch, instruments, INTERVAL_MIN_5, INTERVAL_MIN_1, INTERVAL_MIN_15, OFFER_SIDE_BID, OFFER_SIDE_ASK
import pandas as pd
import MetaTrader5 as mt5
import time
import os

XAU = instruments.INSTRUMENT_FX_METALS_XAU_USD
BTC = instruments.INSTRUMENT_VCCY_BTC_USD

BASE_DIR =  os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def train_data():
    now = datetime.now()
        
    start = datetime(2021, 5, 30)
    end = datetime(2021, 6, 31)
    interval=INTERVAL_MIN_5

    df_bid= fetch(
        instrument=BTC,
        interval=interval,
        offer_side=OFFER_SIDE_BID,
        start = start,
        end = end
    )

    df_ask = fetch(
        instrument=BTC,
        interval=interval,
        offer_side=OFFER_SIDE_ASK,
        start = start,
        end = end
    )

    df = df_bid.join(df_ask, lsuffix='_bid', rsuffix='_ask')
    df = df.reset_index().rename(columns = {'timestamp': 'Timestamp'})
    print(df.tail())

    with open(f"{BASE_DIR}\data\OHLC.csv", "w") as file:
        df.to_csv(file, index = False)
        print("\n\nSuccessfullly saved to file\n")

def test_data(start, end):

    
    now = datetime.now()

    interval=INTERVAL_MIN_5

    df_bid = fetch(
        instrument=instruments.INSTRUMENT_VCCY_BTC_USD,
        interval=interval,
        offer_side=OFFER_SIDE_BID,
        start=start,
        end=end
    )

    df_ask = fetch(
        instrument=instruments.INSTRUMENT_VCCY_BTC_USD,
        interval=interval,
        offer_side=OFFER_SIDE_ASK,
        start=start,
        end=end
    )

    df = df_bid.join(df_ask, lsuffix='_bid', rsuffix='_ask')
    df = df.reset_index().rename(columns= {'timestamp' : 'Timestamp'})
    print("\n\n", df.head(), "\n\n")

    with open(f"{BASE_DIR}\data\OHLC-test.csv", "w") as file:
        df.to_csv(file, index=False)\

    return ("\n\nWrote test data to file\n\n")
