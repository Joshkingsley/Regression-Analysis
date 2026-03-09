import gymnasium as gym
import pandas as pd
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO


class TradingEnv(gym.Env):
    """
    Trading Environment for reinforcement learning.

    Key Improvements:
    1.  **Dense Rewards:** The reward at each step is the change in net worth,
        providing constant feedback.
    2.  **Realistic Portfolio:** Manages cash and holdings separately, reflecting
        a real-world trading account.
    3.  **Lookback Window:** The observation includes the last `N` time steps
        of data, giving the agent context of recent market history.
    4.  **Simplified & Proportional Rewards:** Penalties (like transaction costs)
        are proportional to trade size and directly affect net worth.
    5.  **Cleaner Logic:** The `step` function is broken down into smaller,
        more manageable methods.
    """
    
    INITIAL_BALANCE = 1000.0
    TRANSACTION_FEE_PCT = 0.002
    RISK_PCT_STOP_LOSS = 0.03
    RISK_REWARD_RATIO = 1.5

    def __init__(self, df, lookback_window=15):
        super(TradingEnv, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.lookback_window = lookback_window
        
        self.action_space = spaces.Discrete(3)
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(lookback_window, 16),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.lookback_window
        self.cash = self.INITIAL_BALANCE
        self.shares = 0.0
        self.position = 0 
        self.entry_price = 0.0
        self.net_worth = self.INITIAL_BALANCE
        
        self.stop_loss_price = 0.0
        self.take_profit_price = 0.0
        
        self.returns = [] 
        self.history = {'net_worth': [self.INITIAL_BALANCE]}

        return self._next_observation(), {}

    def _calculate_sharpe_reward(self):
        if len(self.returns) < 20:
            return 0.0
        
        recent_returns = np.array(self.returns[-20:])
        
        recent_returns = recent_returns[np.isfinite(recent_returns)]
        
        if len(recent_returns) < 2: return 0.0
        
        std = np.std(recent_returns)
        if std < 1e-6: return 0.0
        
        sharpe = np.mean(recent_returns) / std

        return float(np.clip(sharpe * 0.1, -5, 5))

    def step(self, action):
        prev_net_worth = self.net_worth
        current_row = self.df.iloc[self.current_step]
        current_price = current_row['Close']
        xgb_signal = int(current_row['xgb_pred'])

        trade_penalty = 0.0
        
        just_traded = False

        if action == 0 and self.position != 0:
            self._close_position(current_price)
            just_traded = True
        
        elif self.position == 0 and action != 0:
            self._execute_trade(action, current_price)
            just_traded = True
            trade_penalty = -0.5 

        
        self._update_net_worth(current_price)
        
        was_forced = self._check_forced_exits(current_price)
        if was_forced:
            just_traded = True

        step_return = np.log(self.net_worth / (prev_net_worth + 1e-9))
        self.returns.append(step_return)

        
        terminated = False
        if self.net_worth <= self.INITIAL_BALANCE * 0.1:
            terminated = True
            
            return self._next_observation(), -100.0, terminated, False, {"net_worth": self.net_worth}

        if self.current_step >= len(self.df) - 1:
            terminated = True

        reward = self._calculate_reward(
            action=action, 
            step_return=step_return, 
            xgb_signal=xgb_signal, 
            trade_penalty=trade_penalty,
            just_traded=just_traded
        )

        self.current_step += 1
        
        return self._next_observation(), float(reward), terminated, False, {"net_worth": self.net_worth}

    def _calculate_reward(self, action, step_return, xgb_signal, trade_penalty, just_traded):
        """
        Custom Reward Function to fix the 'Bleed'
        """

        pnl_reward = step_return * 100.0 
        
        signal_reward = 0.0
        if self.position != 0:
            if (self.position == 1 and xgb_signal == 1):
                signal_reward = 0.1
            elif (self.position == -1 and xgb_signal == 0):
                signal_reward = 0.1
        
        holding_reward = 0.0
        if self.position != 0 and self.net_worth > self.cash:
             holding_reward = 0.01

        if pnl_reward < 0:
            pnl_reward *= 2.0

        total_reward = pnl_reward + trade_penalty + signal_reward + holding_reward
        
        return np.clip(total_reward, -10, 10)
        
    def _next_observation(self):
        start = self.current_step - self.lookback_window
        end = self.current_step
        
        market_obs = self.df.iloc[start:end].values * 2
        
        pnl = 0.0
        if self.position != 0:
            current_price = self.df.iloc[self.current_step]['Close']
            pnl = (current_price - self.entry_price) / (self.entry_price + 1e-9) * self.position

        safe_net_worth = np.clip(self.net_worth / self.INITIAL_BALANCE, -100, 100)

        state_info = np.array([
            float(self.position), 
            float(np.clip(pnl, -10, 10)), 
            float(safe_net_worth)
        ], dtype=np.float32)

        state_ext = np.tile(state_info, (self.lookback_window, 1))
        full_obs = np.hstack([market_obs, state_ext])
    
        full_obs = np.nan_to_num(full_obs, nan=0.0, posinf=0.0, neginf=0.0)
    
        return full_obs.astype(np.float32)

    def _update_net_worth(self, current_price):
        if self.position == 1:
            self.net_worth = self.cash + (self.shares * current_price)
            
        elif self.position == -1:
            self.net_worth = self.cash - (self.shares * current_price)
            
        else:
            self.net_worth = self.cash

    def _close_position(self, price):
        if self.position == 0: return

        self._update_net_worth(price)
        
        fee = self.net_worth * self.TRANSACTION_FEE_PCT
        self.net_worth -= fee
        
        self.cash = self.net_worth
        self.position = 0
        self.shares = 0
        self.entry_price = 0

    def _execute_trade(self, action, current_price):
        actual_spread = current_price * 0.0001 
        
        if self.net_worth <= 0: return 
        
        cost_basis = self.net_worth * 0.95
        self.shares = cost_basis / current_price

        if action == 1:
            self.position = 1
            self.entry_price = current_price + (actual_spread / 2)
            self.cash -= (self.shares * self.entry_price)
            
        elif action == 2: 
            self.position = -1
            self.entry_price = current_price - (actual_spread / 2)
            
            self.cash += (self.shares * self.entry_price)
            
        dist = self.entry_price * self.RISK_PCT_STOP_LOSS
        if action == 1:
            self.stop_loss_price = self.entry_price - dist
            self.take_profit_price = self.entry_price + (dist * self.RISK_REWARD_RATIO)
        else:
            self.stop_loss_price = self.entry_price + dist
            self.take_profit_price = self.entry_price - (dist * self.RISK_REWARD_RATIO)

    def _check_forced_exits(self, current_price):
        if self.position == 1:
            if current_price <= self.stop_loss_price or current_price >= self.take_profit_price:
                self._close_position(current_price)
                return True
        elif self.position == -1:
            if current_price >= self.stop_loss_price or current_price <= self.take_profit_price:
                self._close_position(current_price)
                return True
        return False
