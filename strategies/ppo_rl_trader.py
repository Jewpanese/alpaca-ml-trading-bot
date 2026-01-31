# ppo_rl_trader.py - PPO Reinforcement Learning Trading Agent
# Theory: Agent learns to maximize profit through trial and error

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_tft_multi_timeframe import create_higher_tf_features

print("="*80)
print("PPO REINFORCEMENT LEARNING TRADER")
print("="*80)
print("Agent learns optimal trading policy through experience")
print("Actions: BUY, SELL, HOLD")
print("Reward: Profit from trades")
print("="*80)


class TradingEnvironment:
    """Trading environment for RL agent"""

    def __init__(self, df, position_size_btc=0.01, commission=0.0006):
        self.df = df.reset_index(drop=True)
        self.position_size_btc = position_size_btc
        self.commission = commission

        # State features (technical indicators)
        self.feature_cols = [
            'close', 'volume', 'rsi', 'macd', 'macd_signal',
            'bb_upper', 'bb_lower', 'atr', 'ema_12', 'ema_26'
        ]

        self.reset()

    def reset(self):
        """Reset environment to start"""
        self.current_step = 50  # Start after warmup
        self.position = None
        self.equity = 100000
        self.starting_equity = 100000
        self.trades = []

        return self._get_state()

    def _get_state(self):
        """Get current state (normalized features)"""
        if self.current_step >= len(self.df):
            return np.zeros(len(self.feature_cols) + 2)  # Position and profit

        row = self.df.iloc[self.current_step]

        # Technical features (normalize)
        state = []
        for col in self.feature_cols:
            val = row[col] if col in row else 0
            # Simple normalization
            if col == 'close':
                state.append(val / 100000)  # Price normalized
            elif col == 'volume':
                state.append(min(val / 1000, 10))  # Volume capped
            else:
                state.append(val)

        # Position indicator (0 = no position, 1 = long, -1 = short)
        if self.position is None:
            state.append(0)
        elif self.position['type'] == 'LONG':
            state.append(1)
        else:
            state.append(-1)

        # Current profit %
        profit_pct = (self.equity - self.starting_equity) / self.starting_equity
        state.append(profit_pct)

        return np.array(state, dtype=np.float32)

    def step(self, action):
        """Execute action and return (next_state, reward, done)"""
        # Actions: 0=HOLD, 1=BUY, 2=SELL

        row = self.df.iloc[self.current_step]
        price = row['close']

        reward = 0

        # Execute action
        if action == 1:  # BUY
            if self.position is None:
                self.position = {
                    'type': 'LONG',
                    'entry_price': price,
                    'qty': self.position_size_btc
                }

        elif action == 2:  # SELL
            if self.position is None:
                self.position = {
                    'type': 'SHORT',
                    'entry_price': price,
                    'qty': self.position_size_btc
                }
            elif self.position['type'] == 'LONG':
                # Close long position
                pnl = (price - self.position['entry_price']) * self.position['qty']
                pnl_net = pnl - (self.equity * self.commission)
                self.equity += pnl_net
                reward = pnl_net / self.starting_equity  # Reward as % of starting equity

                self.trades.append({
                    'type': 'LONG',
                    'entry_price': self.position['entry_price'],
                    'exit_price': price,
                    'pnl': pnl_net
                })

                self.position = None

        # Close short on buy signal
        elif action == 1 and self.position is not None and self.position['type'] == 'SHORT':
            pnl = (self.position['entry_price'] - price) * self.position['qty']
            pnl_net = pnl - (self.equity * self.commission)
            self.equity += pnl_net
            reward = pnl_net / self.starting_equity

            self.trades.append({
                'type': 'SHORT',
                'entry_price': self.position['entry_price'],
                'exit_price': price,
                'pnl': pnl_net
            })

            self.position = None

        # Small penalty for holding (encourages action)
        if action == 0:
            reward = -0.0001

        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df)

        # Close position at end
        if done and self.position is not None:
            if self.position['type'] == 'LONG':
                pnl = (price - self.position['entry_price']) * self.position['qty']
            else:
                pnl = (self.position['entry_price'] - price) * self.position['qty']

            pnl_net = pnl - (self.equity * self.commission)
            self.equity += pnl_net
            reward = pnl_net / self.starting_equity

            self.position = None

        next_state = self._get_state()

        return next_state, reward, done


class ActorCritic(nn.Module):
    """PPO Actor-Critic network"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Actor head (policy)
        self.actor = nn.Linear(hidden_dim, action_dim)

        # Critic head (value function)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        features = self.shared(state)
        action_probs = torch.softmax(self.actor(features), dim=-1)
        value = self.critic(features)
        return action_probs, value


class PPOTrader:
    """PPO Reinforcement Learning Trader"""

    def __init__(self, state_dim=12, action_dim=3, lr=0.0003, gamma=0.99,
                 epsilon=0.2, epochs=10):

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n[MODEL] Initializing PPO on {self.device}")

        self.model = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = gamma
        self.epsilon = epsilon
        self.epochs = epochs

        print(f"[OK] PPO model initialized")
        print(f"     State dim: {state_dim}, Action dim: {action_dim}")
        print(f"     Learning rate: {lr}, Gamma: {gamma}, Clip: {epsilon}")

    def select_action(self, state, training=True):
        """Select action using policy"""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_probs, _ = self.model(state)

        if training:
            dist = Categorical(action_probs)
            action = dist.sample()
            return action.item(), dist.log_prob(action).item()
        else:
            return action_probs.argmax().item(), 0

    def train(self, env, episodes=100):
        """Train PPO agent"""
        print(f"\n[TRAIN] Training PPO for {episodes} episodes...")

        best_reward = -float('inf')

        for episode in range(episodes):
            states, actions, rewards, log_probs, values = [], [], [], [], []

            state = env.reset()
            episode_reward = 0

            # Collect trajectory
            while True:
                action, log_prob = self.select_action(state, training=True)

                # Get value estimate
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    _, value = self.model(state_tensor)

                next_state, reward, done = env.step(action)

                states.append(state)
                actions.append(action)
                rewards.append(reward)
                log_probs.append(log_prob)
                values.append(value.item())

                episode_reward += reward
                state = next_state

                if done:
                    break

            # Calculate returns and advantages
            returns = []
            R = 0
            for r in reversed(rewards):
                R = r + self.gamma * R
                returns.insert(0, R)

            returns = torch.FloatTensor(returns).to(self.device)
            values = torch.FloatTensor(values).to(self.device)
            advantages = returns - values

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # PPO update
            states = torch.FloatTensor(np.array(states)).to(self.device)
            actions = torch.LongTensor(actions).to(self.device)
            old_log_probs = torch.FloatTensor(log_probs).to(self.device)

            for _ in range(self.epochs):
                action_probs, new_values = self.model(states)
                dist = Categorical(action_probs)
                new_log_probs = dist.log_prob(actions)

                # Policy loss (PPO clip)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = 0.5 * (returns - new_values.squeeze()).pow(2).mean()

                # Total loss
                loss = policy_loss + value_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Track progress
            if episode_reward > best_reward:
                best_reward = episode_reward

            if (episode + 1) % 10 == 0:
                print(f"[EPISODE {episode+1}/{episodes}] Reward: {episode_reward:.4f} | Best: {best_reward:.4f} | Equity: ${env.equity:,.2f} | Trades: {len(env.trades)}")

        print(f"\n[COMPLETE] Training finished")
        print(f"           Best episode reward: {best_reward:.4f}")

    def backtest(self, env):
        """Run backtest with trained agent"""
        print(f"\n[BACKTEST] Testing PPO agent...")

        state = env.reset()

        while True:
            action, _ = self.select_action(state, training=False)
            next_state, reward, done = env.step(action)
            state = next_state

            if done:
                break

        print(f"[COMPLETE] Backtest finished")
        self.print_results(env)

    def print_results(self, env):
        """Print backtest results"""
        print(f"\n{'='*80}")
        print("PPO RL RESULTS")
        print(f"{'='*80}")

        if len(env.trades) == 0:
            print("No trades executed")
            return

        trades_df = pd.DataFrame(env.trades)

        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl'] > 0).sum()
        losing_trades = (trades_df['pnl'] <= 0).sum()
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if losing_trades > 0 else 1
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        final_return = (env.equity - env.starting_equity) / env.starting_equity

        print(f"\nPerformance:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Winning: {winning_trades} ({winning_trades/total_trades*100:.1f}%)")
        print(f"  Losing: {losing_trades} ({losing_trades/total_trades*100:.1f}%)")
        print(f"  Win Rate: {win_rate*100:.1f}%")

        print(f"\nRisk/Reward:")
        print(f"  Avg Win: ${avg_win:,.2f}")
        print(f"  Avg Loss: ${avg_loss:,.2f}")
        print(f"  RR Ratio: {rr_ratio:.2f}:1")

        print(f"\nReturns:")
        print(f"  Starting Equity: ${env.starting_equity:,.2f}")
        print(f"  Final Equity: ${env.equity:,.2f}")
        print(f"  Total P&L: ${total_pnl:+,.2f}")
        print(f"  Return: {final_return*100:+.2f}%")

        print(f"\n{'='*80}")
        print("GOAL COMPARISON")
        print(f"{'='*80}")
        win_status = "ACHIEVED" if win_rate >= 0.70 else f"MISSING BY {(0.70 - win_rate)*100:.1f}%"
        rr_status = "ACHIEVED" if rr_ratio >= 1.5 else f"MISSING (at {rr_ratio:.2f}:1)"
        print(f"  Win Rate 70%: {win_rate*100:.1f}% | {win_status}")
        print(f"  RR 1.5:1: {rr_ratio:.2f}:1 | {rr_status}")
        print(f"  Profitable: {final_return*100:+.2f}% | {'YES' if final_return > 0 else 'NO'}")
        print(f"{'='*80}\n")


def main():
    """Main entry point"""
    # Load data
    data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'BTCUSD_8h.csv'

    print(f"\n[DATA] Loading data from {data_path}...")
    df = pd.read_csv(data_path, parse_dates=['timestamp'])
    df = create_higher_tf_features(df)
    df = df.dropna().reset_index(drop=True)

    print(f"[OK] Loaded {len(df)} bars")
    print(f"     Range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Create environment
    env = TradingEnvironment(df)

    # Create PPO agent
    agent = PPOTrader(state_dim=12, action_dim=3, lr=0.0003, gamma=0.99, epochs=10)

    # Train agent
    agent.train(env, episodes=100)

    # Backtest
    agent.backtest(env)


if __name__ == "__main__":
    main()
