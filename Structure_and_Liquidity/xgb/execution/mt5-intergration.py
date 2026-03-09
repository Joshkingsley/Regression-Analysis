import MetaTrader5 as mt5

def close_position(position):
    symbol = position.symbol
    volume = position.volume
    pos_type = position.type  
    ticket = position.ticket

    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"{symbol} not found")
        return None
    
    if not symbol_info.visible:
        mt5.symbol_select(symbol, True)

    tick = mt5.symbol_info_tick(symbol)
    
    
    if pos_type == mt5.POSITION_TYPE_BUY:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
    elif pos_type == mt5.POSITION_TYPE_SELL:
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
    else:
        print("Unknown position type")
        return None

    filling_mode = symbol_info.filling_mode

    if filling_mode & 1:  
        fill = mt5.ORDER_FILLING_FOK
    elif filling_mode & 2:
        fill = mt5.ORDER_FILLING_IOC
    else:
        fill = mt5.ORDER_FILLING_RETURN
    order = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 20,
        "magic": 123456,
        "comment": "Closing Position",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": fill,
    }

    response = mt5.order_send(order)
    return response

LAST_SIGNAL_TIME = None

def read_R_output(data):
    global LAST_SIGNAL_TIME
    
    try:
        df = data
        df.columns = df.columns.str.replace('"', '').str.strip()
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return "Error"

    last_row = df.iloc[-1]
    signal = str(last_row["Signal"]).replace('"', '').strip()
    timestamp = last_row["Timestamp"]

    if LAST_SIGNAL_TIME == timestamp:
        print(f"Signal for {timestamp} already executed. Skipping...")
        return "ALREADY_EXECUTED"
    
    if signal == "None":
        print("Signal is None. No trade.")
        return "None"

    target_sl = float(last_row["SL"])
    target_tp = float(last_row["TP"])
    
    symbol = "BTCUSD"
    price_info = mt5.symbol_info_tick(symbol)
    if price_info is None:
        return "Symbol Info Error"
    
    current_price = price_info.ask if signal == "BUY" else price_info.bid
    
    positions = mt5.positions_get(symbol=symbol)
    if len(positions) >= 10:
        print("Maximum positions open")
        return "Max Positions"

    order_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
    
    order = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": 0.01,
        "type": order_type,
        "price": current_price,
        "tp": target_tp, 
        "sl": target_sl,
        "deviation": 10,
        "magic": 123456,
        "comment": f"XGB_{signal}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    for i in range(10):
        result = mt5.order_send(order)
    if result.retcode == mt5.TRADE_RETCODE_DONE:
        print(f"Trade Success: {signal} at {current_price}")
        LAST_SIGNAL_TIME = timestamp
    else:
        print(f"Trade Failed: {result.comment}")

    return f"{signal} executed"
