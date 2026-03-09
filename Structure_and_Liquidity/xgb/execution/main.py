import gymnasium as gym
import pandas as pd
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
from datetime import datetime

model_path = ""

data_path = ""

data = pd.read_csv(data_path)

LOOKBACK_WINDOW = 15

start = datetime(2021, 6, 1)
end = datetime(2024, 12, 31)

#print(train_data())
#print(test_data(start, end))
#main_backtest(model_path, data_path, lookback_window=LOOKBACK_WINDOW)

env = TradingEnv(data, LOOKBACK_WINDOW)
obs, info = env.reset()
print(f"\nObservation shape: {obs.shape}")
print(f"Expected shape: {env.observation_space.shape}\n\n")

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=2e-4, 
    n_steps=2048,       
    batch_size=128,       
    ent_coef=0.1,         
    
    gamma=0.99,           
    verbose=1,
    tensorboard_log="./ppo_trading_logs/"
)

print("Training Agent...")
model.learn(total_timesteps=1000000)

model.save("C:/Users/kings/R_4_VS/Structure_and_Liquidity/models/ppo_trader/ppo_trader")
print("Model saved.")

def run_backtest(model, env):
    """
    Runs the backtest loop using the provided model and environment.
    
    Returns:
        A dictionary containing the results (equity curve, trade log, etc.).
    """

    obs, info = env.reset()
    done = False
    
    equity_curve = [env.net_worth]
    trade_log = []
    
    prev_position = 0
    current_trade = {}

    print("🚀 Starting Backtest...")
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

        equity_curve.append(env.net_worth)

        current_position = env.position
        
        if current_position != 0 and prev_position == 0:
            current_trade = {
                'entry_step': env.current_step,
                'entry_price': env.entry_price,
                'direction': 'Long' if current_position == 1 else 'Short',
            }

        if current_position == 0 and prev_position != 0:
            current_trade['exit_step'] = env.current_step
            current_trade['exit_price'] = env.df.iloc[env.current_step]['Close']
            
            if current_trade['direction'] == 'Long':
                pnl = current_trade['exit_price'] - current_trade['entry_price']
            else:
                pnl = current_trade['entry_price'] - current_trade['exit_price']
            
            current_trade['pnl'] = pnl 
            trade_log.append(current_trade)
            current_trade = {}

        prev_position = current_position
        
    print("✅ Backtest Complete!")
    return {
        'equity_curve': equity_curve,
        'trade_log': trade_log,
        'initial_balance': env.INITIAL_BALANCE,
        'df': env.df
    }

def calculate_metrics(results):
    """Calculates performance metrics from backtest results."""

    equity_curve = pd.Series(results['equity_curve'])
    initial_balance = results['initial_balance']
    trade_log = results['trade_log']
    
    total_return_pct = ((equity_curve.iloc[-1] - initial_balance) / initial_balance) * 100
    
    peak = equity_curve.expanding(min_periods=1).max()
    drawdown = (equity_curve - peak) / peak
    max_drawdown_pct = drawdown.min() * 100
    
    candles_per_year = 105120 
    returns = equity_curve.pct_change().dropna()
    
    if returns.std() > 1e-6:
      sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(candles_per_year)
    else:
      sharpe_ratio = 0.0

    if not trade_log:
        return {
            "Final Account Value": f"${equity_curve.iloc[-1]:.2f}",
            "Total Return": f"{total_return_pct:.2f}%",
            "Max Drawdown": f"{max_drawdown_pct:.2f}%",
            "Annualized Sharpe Ratio": f"{sharpe_ratio:.2f}",
            "Total Trades": 0,
            "Win Rate": "N/A",
            "Profit Factor": "N/A",
        }

    pnl_values = [trade['pnl'] for trade in trade_log]
    winning_trades = [p for p in pnl_values if p > 0]
    losing_trades = [p for p in pnl_values if p < 0]

    win_rate = (len(winning_trades) / len(trade_log)) * 100 if trade_log else 0
    
    total_profit = sum(winning_trades)
    total_loss = abs(sum(losing_trades))
    profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')

    return {
        "Final Account Value": f"${equity_curve.iloc[-1]:.2f}",
        "Total Return": f"{total_return_pct:.2f}%",
        "Max Drawdown": f"{max_drawdown_pct:.2f}%",
        "Annualized Sharpe Ratio": f"{sharpe_ratio:.2f}",
        "Total Trades": len(trade_log),
        "Win Rate": f"{win_rate:.2f}%",
        "Profit Factor": f"{profit_factor:.2f}",
    }

def plot_results(results, metrics):
    """Plots the equity curve and Buy & Hold strategy."""

    equity_curve = results['equity_curve']
    df = results['df']
    initial_balance = results['initial_balance']
    
    buy_and_hold = initial_balance * (df['Close'] / df['Close'].iloc[0])
    
    plt.figure(figsize=(15, 7))
    plt.plot(equity_curve, label='RL Agent Equity', color='blue', linewidth=2)
    plt.plot(buy_and_hold.values, label='Buy & Hold Market', color='gray', linestyle='--')
    
    plt.title(f'Equity Curve: RL Agent vs. Buy & Hold\nTotal Return: {metrics["Total Return"]} | Sharpe: {metrics["Annualized Sharpe Ratio"]}', fontsize=16)
    plt.xlabel('Candles (5-min intervals)')
    plt.ylabel('Portfolio Value ($)')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main_backtest(model_path, test_csv_path, lookback_window=15):
    """
    Main function to orchestrate the backtesting process.
    """

    df_test = pd.read_csv(test_csv_path)
    model = PPO.load(model_path)
    
    env_test = TradingEnv(df_test, lookback_window=lookback_window)
    
    
    results = run_backtest(model, env_test)
    
    metrics = calculate_metrics(results)
    
    print("\n--- Backtest Summary ---")
    for key, value in metrics.items():
        print(f"{key:<25}: {value}")
    
    with open("rl_returns_log.txt", "a") as file:
        file.write(f"--- Backtest Report for {model_path} on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        for key, value in metrics.items():
            file.write(f"{key:<25}: {value}\n")
        file.write("\n")

    plot_results(results, metrics)
