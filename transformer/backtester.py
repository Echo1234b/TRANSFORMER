import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Callable


@dataclass
class BacktestConfig:
	# Trading config
	initial_capital: float = 1000.0
	lot_size: float = 0.10
	max_open_positions: int = 1
	
	# Costs and instrument config
	point_size: float = 0.0001
	spread_pips: float = 0.0
	usd_per_point_for_0_01_lot: float = 1.0
	
	# Risk controls
	enable_tp: bool = False
	enable_sl: bool = False
	take_profit_pips: float = 0.0
	stop_loss_pips: float = 0.0
	
	# Safety
	stop_price_threshold: Optional[float] = None  # if set, stop opening new trades when price crosses
	min_equity_cap: Optional[float] = None        # if set, stop when equity falls below this
	max_equity_cap: Optional[float] = None        # if set, stop when equity rises above this


@dataclass
class Trade:
	entry_time: str
	exit_time: str
	direction: str   # 'BUY' or 'SELL'
	entry_price: float
	exit_price: float
	lot_size: float
	pnl_usd: float
	notes: str = ""


class RenkoBacktester:
	def __init__(self, config: BacktestConfig):
		self.config = config
	
	def _points_to_usd(self, points: float, lot_size: float) -> float:
		# Scale linearly by lot size (relative to 0.01 lot baseline)
		scale = lot_size / 0.01
		return points * self.config.usd_per_point_for_0_01_lot * scale
	
	def run(
		self,
		ohlc_df,
		renko_bricks: List[Dict],
		progress_callback: Optional[Callable[[int, int, int, float], None]] = None,
		progress_every: int = 500
	) -> Dict:
		"""
		Run a simple backtest:
		- Signal comes from the PREVIOUS brick's direction.
		- Open a trade at the OPEN of the current brick.
		- Close the trade at the CLOSE of the same current brick (1-brick duration).
		- Optional TP/SL can close earlier, based on brick Open +/- TP/SL.
		- Trades are executed on OHLC price domain but priced using brick open/close levels.
		"""
		if not renko_bricks:
			return {
				'metrics': {
					'final_capital': self.config.initial_capital,
					'num_trades': 0,
					'total_return': 0.0,
					'max_drawdown': 0.0,
					'win_rate': 0.0,
					'gross_profit': 0.0,
					'gross_loss': 0.0
				},
				'trades': []
			}
		
		capital = self.config.initial_capital
		equity_curve = [capital]
		trades: List[Trade] = []
		gross_profit = 0.0
		gross_loss = 0.0
		
		# Iterate bricks; use previous brick Type to decide direction for current brick
		prev_open_price: Optional[float] = None
		total_steps = max(1, len(renko_bricks) - 1)
		for i in range(1, len(renko_bricks)):
			prev_brick = renko_bricks[i - 1]
			curr_brick = renko_bricks[i]
			
			curr_open = float(curr_brick['Open'])
			curr_close = float(curr_brick['Close'])
			curr_time = str(curr_brick['Date'])
			
			# Safety: price threshold (stop opening new trades)
			if self.config.stop_price_threshold is not None:
				if prev_open_price is not None:
					thr = float(self.config.stop_price_threshold)
					crossed = (
						(prev_open_price < thr <= curr_open) or
						(prev_open_price > thr >= curr_open)
					)
					if crossed:
						break
			
			# Safety: equity caps
			if self.config.min_equity_cap is not None and capital <= self.config.min_equity_cap:
				break
			if self.config.max_equity_cap is not None and capital >= self.config.max_equity_cap:
				break
			
			if progress_callback is not None and (i % max(1, progress_every) == 0):
				try:
					progress_callback(i, total_steps, len(trades), capital)
				except Exception:
					pass
			
			prev_open_price = curr_open
			
			# Determine direction from previous brick
			if prev_brick['Type'] == 'Up':
				direction = 'BUY'
			else:
				direction = 'SELL'
			
			# One position per brick per spec; respect max_open_positions if >1 (not overlapping in this simple model)
			if self.config.max_open_positions <= 0:
				continue
			
			entry_price = curr_open
			exit_price = curr_close
			exit_time = curr_time
			
			# TP/SL (evaluated within the single-brick move using brick extremity assumption)
			notes = ""
			if self.config.enable_tp or self.config.enable_sl:
				# Estimate intra-brick high/low range using brick open/close
				high_price = max(curr_open, curr_close)
				low_price = min(curr_open, curr_close)
				
				if direction == 'BUY':
					if self.config.enable_tp:
						tp_price = entry_price + self.config.take_profit_pips * self.config.point_size
						if high_price >= tp_price:
							exit_price = tp_price
							notes = "TP hit"
					if self.config.enable_sl and notes == "":
						sl_price = entry_price - self.config.stop_loss_pips * self.config.point_size
						if low_price <= sl_price:
							exit_price = sl_price
							notes = "SL hit"
				else:  # SELL
					if self.config.enable_tp:
						tp_price = entry_price - self.config.take_profit_pips * self.config.point_size
						if low_price <= tp_price:
							exit_price = tp_price
							notes = "TP hit"
					if self.config.enable_sl and notes == "":
						sl_price = entry_price + self.config.stop_loss_pips * self.config.point_size
						if high_price >= sl_price:
							exit_price = sl_price
							notes = "SL hit"
			
			# Spread cost (entry + exit)
			spread_points = self.config.spread_pips * (self.config.point_size / self.config.point_size)  # 1 pip = 1 pip
			# Apply as a price disadvantage:
			if direction == 'BUY':
				entry_price += spread_points * self.config.point_size
				exit_price -= spread_points * self.config.point_size
			else:
				entry_price -= spread_points * self.config.point_size
				exit_price += spread_points * self.config.point_size
			
			# PnL in points then USD
			move_points = (exit_price - entry_price) / self.config.point_size
			if direction == 'SELL':
				move_points = -move_points
			pnl_usd = self._points_to_usd(move_points, self.config.lot_size)
			
			capital += pnl_usd
			if pnl_usd >= 0:
				gross_profit += pnl_usd
			else:
				gross_loss += -pnl_usd
			
			trades.append(Trade(
				entry_time=curr_time,
				exit_time=exit_time,
				direction=direction,
				entry_price=entry_price,
				exit_price=exit_price,
				lot_size=self.config.lot_size,
				pnl_usd=pnl_usd,
				notes=notes
			))
			equity_curve.append(capital)
			
			# Equity caps after trade
			if self.config.min_equity_cap is not None and capital <= self.config.min_equity_cap:
				break
			if self.config.max_equity_cap is not None and capital >= self.config.max_equity_cap:
				break
		
		# Final progress callback
		if progress_callback is not None:
			try:
				progress_callback(total_steps, total_steps, len(trades), capital)
			except Exception:
				pass
		
		# Metrics
		num_trades = len(trades)
		wins = sum(1 for t in trades if t.pnl_usd > 0)
		win_rate = (wins / num_trades) if num_trades > 0 else 0.0
		total_return = (capital - self.config.initial_capital) / max(self.config.initial_capital, 1e-9)
		
		# Max drawdown on equity curve
		eq = np.array(equity_curve, dtype=float)
		running_max = np.maximum.accumulate(eq)
		drawdown = (running_max - eq) / np.maximum(running_max, 1e-9)
		max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0
		
		return {
			'metrics': {
				'final_capital': float(capital),
				'num_trades': int(num_trades),
				'total_return': float(total_return),
				'max_drawdown': float(max_dd),
				'win_rate': float(win_rate),
				'gross_profit': float(gross_profit),
				'gross_loss': float(gross_loss),
			},
			'trades': [asdict(t) for t in trades]
		}

