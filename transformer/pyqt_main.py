import sys
import os
import traceback
import importlib.util
import sqlite3
import json
from dataclasses import asdict
import numpy as np
import time
from typing import Optional, Dict, List
import csv
from datetime import datetime

from PyQt5.QtWidgets import (
	QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
	QTabWidget, QLabel, QLineEdit, QPushButton, QTextEdit, QGroupBox,
	QGridLayout, QStatusBar, QDoubleSpinBox, QSpinBox, QFileDialog, QMessageBox, QCheckBox, QProgressBar,
	QTableWidget, QTableWidgetItem
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

try:
	from .renko_lib import calculate_renko  # package import
except Exception:
	from renko_lib import calculate_renko   # script import

# MT5 is imported lazily only when live trading starts.
MT5_AVAILABLE = False
MT5_PKG_AVAILABLE = False


class RenkoTestThread(QThread):
	log_signal = pyqtSignal(str)
	finished_signal = pyqtSignal(bool, dict, list)
	progress_signal = pyqtSignal(int, str)  # percent, message
	
	def __init__(self, csv_path: str, brick_size: float, bt_config: Dict):
		super().__init__()
		self.csv_path = csv_path
		self.brick_size = brick_size
		self.bt_config = bt_config
	
	def _load_csv(self, path: str) -> Dict[str, np.ndarray]:
		# Supports comma or tab separated with MT5 headers, without pandas import at startup.
		with open(path, mode='r', encoding='utf-8') as f:
			first_line = f.readline()
			f.seek(0)
			delimiter = '\t' if '\t' in first_line else ','
			reader = csv.DictReader(f, delimiter=delimiter)
			fieldnames = reader.fieldnames or []
			header_map = {h.strip('<>').strip().lower(): h for h in fieldnames}
			
			def get_key(*names):
				for n in names:
					if n in header_map:
						return header_map[n]
				return None
			
			open_key = get_key('open')
			high_key = get_key('high')
			low_key = get_key('low')
			close_key = get_key('close')
			date_key = get_key('date')
			time_key = get_key('time')
			time_eet_key = get_key('time (eet)')
			
			if high_key is None or low_key is None:
				raise ValueError("CSV must contain High and Low columns")
			if close_key is None:
				raise ValueError("CSV must contain Close column")
			
			times, opens, highs, lows, closes = [], [], [], [], []
			idx = 0
			for row in reader:
				try:
					c = float(row[close_key])
					h = float(row[high_key])
					l = float(row[low_key])
					o = float(row[open_key]) if open_key else c
					
					if time_eet_key:
						t = str(row[time_eet_key])
					elif date_key and time_key:
						t = f"{row[date_key]} {row[time_key]}"
					elif date_key:
						t = str(row[date_key])
					else:
						t = str(idx)
					
					times.append(t)
					opens.append(o)
					highs.append(h)
					lows.append(l)
					closes.append(c)
					idx += 1
					if idx % 50000 == 0:
						self.progress_signal.emit(10, f"CSV parsing: {idx} valid rows parsed...")
						self.log_signal.emit(f"[CSV] Parsed {idx} valid rows...")
				except Exception:
					continue
		
		if not closes:
			raise ValueError("No valid OHLC rows found in CSV")
		
		return {
			'time': np.array(times, dtype=object),
			'open': np.array(opens, dtype=float),
			'high': np.array(highs, dtype=float),
			'low': np.array(lows, dtype=float),
			'close': np.array(closes, dtype=float),
		}
	
	def run(self):
		try:
			t0 = time.time()
			self.progress_signal.emit(1, "Loading CSV...")
			self.log_signal.emit("Step 1/3: Loading CSV...")
			ohlc = self._load_csv(self.csv_path)
			n_rows = len(ohlc['close'])
			self.log_signal.emit(f"[CSV] Loaded {n_rows} rows in {time.time() - t0:.2f}s")
			self.progress_signal.emit(25, f"CSV loaded: {n_rows} rows")
			
			self.log_signal.emit("Step 2/3: Generating Renko bricks...")
			t1 = time.time()
			h = ohlc['high']
			l = ohlc['low']
			c = ohlc['close']
			d = ohlc['time'].astype(str)
			
			last_progress_emit = {'value': 25}
			def renko_progress(i, total, brick_count):
				if total <= 0:
					return
				phase = 25 + int((i / total) * 55)  # 25..80
				phase = max(last_progress_emit['value'], phase)
				if phase - last_progress_emit['value'] >= 2:
					last_progress_emit['value'] = phase
					self.progress_signal.emit(phase, f"Renko building: {i}/{total} bars, {brick_count} bricks")
			
			bricks = calculate_renko(
				h, l, c, d, self.brick_size, max_bricks=100000,
				progress_callback=renko_progress, progress_every=5000
			)
			self.log_signal.emit(f"[RENKO] Generated {len(bricks)} bricks in {time.time() - t1:.2f}s")
			self.progress_signal.emit(82, f"Renko generated: {len(bricks)} bricks")
			
			self.log_signal.emit("Step 3/3: Running backtest...")
			self.progress_signal.emit(85, "Preparing backtest...")
			t2 = time.time()
			# Lazy import so UI startup is not blocked by heavy dependencies
			from backtester import BacktestConfig, RenkoBacktester
			self.log_signal.emit("[BACKTEST] Imported backtester module.")
			self.progress_signal.emit(88, "Backtester initialized...")
			bt = RenkoBacktester(BacktestConfig(**self.bt_config))
			# Backtester currently uses Renko bricks for simulation logic, so pass None for OHLC payload
			ohlc_df = None
			self.progress_signal.emit(90, "Backtest simulation in progress...")
			last_bt_progress = {'p': 90}
			def bt_progress(i, total, trades_count, capital):
				if total <= 0:
					return
				phase = 90 + int((i / total) * 9)  # 90..99
				phase = max(last_bt_progress['p'], phase)
				if phase - last_bt_progress['p'] >= 1:
					last_bt_progress['p'] = phase
					self.progress_signal.emit(
						phase,
						f"Backtest: {i}/{total} bricks, trades={trades_count}, capital={capital:.2f}"
					)
				if i % 1000 == 0:
					self.log_signal.emit(
						f"[BACKTEST] progress {i}/{total} bricks | trades={trades_count} | capital={capital:.2f}"
					)
			
			results = bt.run(ohlc_df, bricks, progress_callback=bt_progress, progress_every=200)
			self.log_signal.emit(f"[BACKTEST] Complete in {time.time() - t2:.2f}s")
			self.log_signal.emit(f"[TOTAL] End-to-end completed in {time.time() - t0:.2f}s")
			self.progress_signal.emit(100, "Completed")
			
			self.finished_signal.emit(True, results, bricks)
		except Exception as e:
			self.progress_signal.emit(0, "Failed")
			self.log_signal.emit(f"ERROR: {e}")
			self.finished_signal.emit(False, {'error': str(e)}, [])


class LiveRenkoThread(QThread):
	log_signal = pyqtSignal(str)
	status_signal = pyqtSignal(str)
	event_signal = pyqtSignal(dict)
	
	def __init__(self, connector: "MT5Connector", cfg: Dict):
		super().__init__()
		self.connector = connector
		self.cfg = cfg
		self.running = True
		self.managed_tickets: List[int] = []
		self.last_brick_count = 0
		self.start_balance: Optional[float] = None
		self.prev_mid_price: Optional[float] = None
		self.session_start_mt5: Optional[datetime] = None
		self.session_start_price: Optional[float] = None
		# Live tick-based Renko state
		self.last_brick_close: Optional[float] = None
		self.last_trend: int = 0  # 0: none, 1: Up, -1: Down
		# Map MT5 ticket -> our internal center_id so close events can be labeled
		# without relying on MT5 order comment (which some brokers reject).
		self.ticket_to_center_id: Dict[int, str] = {}

	def _compute_live_day_start_utc(self) -> datetime:
		"""
		Return most recent "day start" boundary: 00:00 or 01:00 (UTC).
		This reduces how much historical Renko data we process when starting live.
		"""
		now = datetime.utcnow()
		start = None
		for hour in (0, 1):
			c = now.replace(hour=hour, minute=0, second=0, microsecond=0)
			if c <= now:
				start = c
		return start or now.replace(hour=0, minute=0, second=0, microsecond=0)

	def _timeframe_minutes(self, timeframe: str) -> int:
		tf = (timeframe or "").upper().strip()
		tf_map = {
			"M1": 1,
			"M5": 5,
			"M15": 15,
			"M30": 30,
			"H1": 60,
			"H4": 240,
			"D1": 1440,
		}
		return int(tf_map.get(tf, 1))

	def _extract_center_id_from_comment(self, comment: Optional[str]) -> Optional[str]:
		"""Extracts center_id from the comment format we generate on open."""
		if not comment:
			return None
		marker = "center_id="
		i = comment.find(marker)
		if i == -1:
			return None
		val = comment[i + len(marker):]
		if "|" in val:
			val = val.split("|", 1)[0]
		return val.strip()
	
	def stop(self):
		self.running = False
	
	def _compute_tp_sl(self, direction: str, current_price: Dict) -> Dict[str, Optional[float]]:
		point_size = float(self.cfg['point_size'])
		tp_pips = float(self.cfg['tp_pips'])
		sl_pips = float(self.cfg['sl_pips'])
		enable_tp = bool(self.cfg['enable_tp'])
		enable_sl = bool(self.cfg['enable_sl'])
		
		if direction == 'BUY':
			entry = current_price['ask']
			tp = entry + tp_pips * point_size if enable_tp and tp_pips > 0 else None
			sl = entry - sl_pips * point_size if enable_sl and sl_pips > 0 else None
		else:
			entry = current_price['bid']
			tp = entry - tp_pips * point_size if enable_tp and tp_pips > 0 else None
			sl = entry + sl_pips * point_size if enable_sl and sl_pips > 0 else None
		return {'tp': tp, 'sl': sl}
	
	def _get_account_equity(self) -> Optional[float]:
		try:
			import MetaTrader5 as mt5
			info = mt5.account_info()
			if info:
				return float(info.equity)
		except Exception:
			return None
		return None
	
	def _close_managed_positions(self):
		if not self.managed_tickets:
			return []
		closed = 0
		closed_details = []
		open_positions = self.connector.get_open_positions()
		open_map = {int(p.get('ticket')): p for p in open_positions}
		for ticket in list(self.managed_tickets):
			pos = open_map.get(int(ticket))
			# If the ticket is already gone (TP/SL/manual), drop it from managed list.
			if not pos:
				self.managed_tickets.remove(ticket)
				continue
			center_id = self.ticket_to_center_id.get(int(ticket))
			if self.connector.close_position(ticket):
				closed += 1
				# Prefer our in-memory mapping; fallback to parsing comment for older sessions.
				if center_id is None:
					center_id = self._extract_center_id_from_comment(pos.get('comment'))
				self.ticket_to_center_id.pop(int(ticket), None)
				closed_details.append({
					'ticket': ticket,
					'symbol': pos.get('symbol'),
					'direction': pos.get('type'),
					'volume': pos.get('volume'),
					'price_open': pos.get('price_open'),
					'price_close': pos.get('price_current'),
					'profit': pos.get('profit'),
					'center_id': center_id,
				})
				self.managed_tickets.remove(ticket)
			else:
				# Close failed; keep ticket so we can retry on the next brick.
				self.log_signal.emit(f"Close failed for managed ticket={ticket} (will retry next brick).")
		if closed > 0:
			self.log_signal.emit(f"Closed {closed} managed position(s) on brick close.")
		return closed_details
	
	def _open_positions(self, symbol: str, direction: str, center_id: str):
		max_open_positions = int(self.cfg['max_open_positions'])
		lot = float(self.cfg['lot_size'])
		
		current_positions = self.connector.get_open_positions(symbol)
		available_slots = max(0, max_open_positions - len(current_positions))
		if available_slots <= 0:
			self.log_signal.emit("Max open positions reached; skipping new entry.")
			return []
		
		price_info = self.connector.get_current_price(symbol)
		if not price_info:
			self.log_signal.emit("Could not fetch current price for entry.")
			return []
		
		levels = self._compute_tp_sl(direction, price_info)
		opened = 0
		opened_details = []
		for _ in range(available_slots):
			ticket = self.connector.place_order(
				symbol=symbol,
				order_type=direction,
				lot_size=lot,
				take_profit=levels['tp'],
				stop_loss=levels['sl'],
				# Keep comment short/constant because MT5 brokers can reject some comment values.
				comment="Transformer Renko Live",
			)
			if ticket is not None:
				self.managed_tickets.append(ticket)
				self.ticket_to_center_id[int(ticket)] = center_id
				opened += 1
				opened_details.append({
					'ticket': int(ticket),
					'symbol': symbol,
					'direction': direction,
					'volume': lot,
					'price_open': price_info.get('ask') if direction == 'BUY' else price_info.get('bid'),
					'tp': levels.get('tp'),
					'sl': levels.get('sl'),
					'center_id': center_id,
				})
		if opened > 0:
			self.log_signal.emit(f"Opened {opened} {direction} position(s) for next brick.")
		else:
			self.log_signal.emit(
				f"No {direction} position opened (attempted={available_slots}). "
				"Check MT5 order settings/symbol permissions and terminal logs."
			)
		return opened_details
	
	def run(self):
		symbol = self.cfg['symbol']
		timeframe = self.cfg['timeframe']
		brick_size = float(self.cfg['brick_size'])
		poll_sec = float(self.cfg['poll_sec'])
		tf_minutes = self._timeframe_minutes(timeframe)
		reconnect_delay_sec = 2.0
		
		def connect_with_retry():
			while self.running:
				self.status_signal.emit("Connecting to MT5...")
				ok = self.connector.connect(
					login=int(self.cfg['login']),
					password=str(self.cfg['password']),
					server=str(self.cfg['server'])
				)
				if ok:
					return True
				self.log_signal.emit("MT5 connection/login failed. Retrying...")
				self.event_signal.emit({
					'event_kind': 'system',
					'event_type': 'connection_retry',
					'timestamp': datetime.utcnow().isoformat(),
					'message': "MT5 connection/login failed. Retrying...",
				})
				time.sleep(reconnect_delay_sec)
			return False

		if not connect_with_retry():
			self.status_signal.emit("Live stopped (connection failed)")
			return
		
		self.log_signal.emit("Connected to MT5.")
		self.event_signal.emit({
			'event_kind': 'system',
			'event_type': 'connected',
			'timestamp': datetime.utcnow().isoformat(),
			'message': "Connected to MT5.",
		})
		self.start_balance = self._get_account_equity()
		if self.start_balance is not None:
			self.log_signal.emit(f"Start equity: {self.start_balance:.2f}")
		# Live brick tracking must start from MT5 platform time (not UTC/local clock).
		price_info = self.connector.get_current_price(symbol)
		mt5_start = price_info.get('time') if isinstance(price_info, dict) else None
		self.session_start_mt5 = mt5_start if isinstance(mt5_start, datetime) else datetime.now()
		if isinstance(price_info, dict):
			bid = price_info.get('bid')
			ask = price_info.get('ask')
			if bid is not None and ask is not None:
				self.session_start_price = (float(bid) + float(ask)) / 2.0
		self.log_signal.emit(
			f"Live brick detection baseline set at session start (MT5 platform time): {self.session_start_mt5}"
		)
		if self.session_start_price is not None:
			self.log_signal.emit(
				f"Live Renko anchor price set from MT5 start tick: {self.session_start_price:.5f}"
			)

		# Initialize Renko grid using the MT5 start mid-price anchor.
		if self.session_start_price is not None and brick_size > 0:
			# Match renko_lib behavior: floor mid-price to brick grid.
			self.last_brick_close = (self.session_start_price // brick_size) * brick_size
			self.last_trend = 0  # Start with "no trend" state.
			self.last_brick_count = 0
			self.log_signal.emit(
				f"Renko state init: last_brick_close={self.last_brick_close:.5f}, last_trend={self.last_trend}"
			)
		
		self.status_signal.emit("Live running")
		
		try:
			while self.running:
				# Safety: equity caps
				eq = self._get_account_equity()
				min_cap = self.cfg.get('min_equity_cap')
				max_cap = self.cfg.get('max_equity_cap')
				if eq is not None:
					if min_cap is not None and eq <= min_cap:
						self.log_signal.emit(f"Safety stop: equity {eq:.2f} <= min cap {min_cap:.2f}")
						self.event_signal.emit({
							'event_kind': 'system',
							'event_type': 'safety_stop_equity_min',
							'timestamp': datetime.utcnow().isoformat(),
							'equity': eq,
							'threshold': min_cap,
						})
						closed_details = self._close_managed_positions()
						for d in closed_details:
							self.event_signal.emit({
								'event_kind': 'trade',
								'event_type': 'close',
								'timestamp': datetime.utcnow().isoformat(),
								'reason': 'safety_equity_min',
								**d,
							})
						break
					if max_cap is not None and eq >= max_cap:
						self.log_signal.emit(f"Safety stop: equity {eq:.2f} >= max cap {max_cap:.2f}")
						self.event_signal.emit({
							'event_kind': 'system',
							'event_type': 'safety_stop_equity_max',
							'timestamp': datetime.utcnow().isoformat(),
							'equity': eq,
							'threshold': max_cap,
						})
						closed_details = self._close_managed_positions()
						for d in closed_details:
							self.event_signal.emit({
								'event_kind': 'trade',
								'event_type': 'close',
								'timestamp': datetime.utcnow().isoformat(),
								'reason': 'safety_equity_max',
								**d,
							})
						break
				
				# Safety: price threshold
				stop_price = self.cfg.get('stop_price_threshold')
				if stop_price is not None and stop_price > 0:
					p = self.connector.get_current_price(symbol)
					if p is not None:
						mid = (p['bid'] + p['ask']) / 2.0
						if self.prev_mid_price is not None:
							crossed = (
								(self.prev_mid_price < stop_price <= mid) or
								(self.prev_mid_price > stop_price >= mid)
							)
							if crossed:
								self.log_signal.emit(
									f"Safety stop: price crossed threshold {stop_price:.5f} at {mid:.5f}."
								)
								self.event_signal.emit({
									'event_kind': 'system',
									'event_type': 'safety_stop_price',
									'timestamp': datetime.utcnow().isoformat(),
									'mid_price': mid,
									'threshold': stop_price,
								})
								closed_details = self._close_managed_positions()
								for d in closed_details:
									self.event_signal.emit({
										'event_kind': 'trade',
										'event_type': 'close',
										'timestamp': datetime.utcnow().isoformat(),
										'reason': 'safety_price_cross',
										**d,
									})
								break
						self.prev_mid_price = mid
				
				# Tick-based Renko:
				# - fetch current bid/ask tick
				# - update Renko state incrementally
				# - when bricks are formed, close/open positions immediately (brick-synchronized)
				tick = self.connector.get_current_price(symbol)
				if tick is None or 'bid' not in tick or 'ask' not in tick:
					# Connection likely dropped (or symbol not available yet) -> reconnect loop.
					self.log_signal.emit("Tick stream unavailable. Attempting MT5 reconnect...")
					self.event_signal.emit({
						'event_kind': 'system',
						'event_type': 'connection_lost',
						'timestamp': datetime.utcnow().isoformat(),
						'message': "Tick stream unavailable. Attempting reconnect.",
					})
					try:
						self.connector.disconnect()
					except Exception:
						pass
					if not connect_with_retry():
						break
					self.event_signal.emit({
						'event_kind': 'system',
						'event_type': 'reconnected',
						'timestamp': datetime.utcnow().isoformat(),
						'message': "Reconnected to MT5.",
					})
					time.sleep(poll_sec)
					continue

				# Enforce strict "start detecting from session start" using MT5 tick time.
				if self.session_start_mt5 is not None and isinstance(tick.get('time'), datetime):
					if tick['time'] <= self.session_start_mt5:
						time.sleep(poll_sec)
						continue

				high = float(tick['ask'])
				low = float(tick['bid'])
				brick_time = str(tick.get('time'))

				if self.last_brick_close is None:
					# If anchor failed, initialize lazily on first tick.
					self.last_brick_close = ( (high + low) / 2.0 // brick_size ) * brick_size
					self.last_trend = 0
					time.sleep(poll_sec)
					continue

				# Create only ONE brick per poll to keep execution prices consistent
				# (avoid opening/closing multiple centers within the same tick snapshot).
				new_b = None
				prev_close = self.last_brick_close
				mb = False
				# Follow renko_lib reversal rule exactly:
				# - Continuation requires +/- 1*brick_size
				# - Reversal requires +/- 2*brick_size (opposite direction)
				if self.last_trend == 0:
					# Priority: Up then Down
					if high >= prev_close + brick_size:
						new_close = prev_close + brick_size
						self.last_trend = 1
						brick_type = 'Up'
						mb = True
					elif low <= prev_close - brick_size:
						new_close = prev_close - brick_size
						self.last_trend = -1
						brick_type = 'Down'
						mb = True
				elif self.last_trend == 1:
					# Priority: Up continuation then Down reversal (1*brick_size)
					if high >= prev_close + brick_size:
						new_close = prev_close + brick_size
						brick_type = 'Up'
						mb = True
					elif low <= prev_close - brick_size:
						new_close = prev_close - brick_size
						self.last_trend = -1
						brick_type = 'Down'
						mb = True
				elif self.last_trend == -1:
					# Priority: Down continuation then Up reversal (1*brick_size)
					if low <= prev_close - brick_size:
						new_close = prev_close - brick_size
						brick_type = 'Down'
						mb = True
					elif high >= prev_close + brick_size:
						new_close = prev_close + brick_size
						self.last_trend = 1
						brick_type = 'Up'
						mb = True

				if mb:
					self.last_brick_close = new_close
					self.last_brick_count += 1
					new_b = {
						'brick_index': self.last_brick_count,
						'brick_time': brick_time,
						'brick_open': float(prev_close),
						'brick_close': float(new_close),
						'brick_type': brick_type,
						'total_bricks': self.last_brick_count,
					}


				if new_b:
					self.log_signal.emit(f"Tick caused Renko brick formed: index={new_b['brick_index']} type={new_b['brick_type']} (total={self.last_brick_count})")

					brick_index = new_b['brick_index']
					brick_type = new_b['brick_type']
					brick_open = new_b['brick_open']
					brick_close = new_b['brick_close']
					brick_time = new_b['brick_time']
					current_brick_type = brick_type

					# Brick close event
					self.event_signal.emit({
						'event_kind': 'brick',
						'event_type': 'closed',
						'timestamp': datetime.utcnow().isoformat(),
						'brick_index': brick_index,
						'brick_time': brick_time,
						'brick_open': brick_open,
						'brick_close': brick_close,
						'brick_type': brick_type,
						'total_bricks': new_b.get('total_bricks'),
					})

					# Close at brick close
					closed_details = self._close_managed_positions()
					for d in closed_details:
						self.event_signal.emit({
							'event_kind': 'trade',
							'event_type': 'close',
							'timestamp': datetime.utcnow().isoformat(),
							'reason': 'brick_close',
							'brick_time': brick_time,
							'brick_type': brick_type,
							**d,
						})

					# Open for NEXT brick open, signal depends on previous (just-closed) brick direction.
					signal = 'BUY' if brick_type == 'Up' else 'SELL'
					next_center_id = f"brick_{brick_index + 1}"
					opened_details = self._open_positions(symbol, signal, center_id=next_center_id)
					for d in opened_details:
						self.event_signal.emit({
							'event_kind': 'trade',
							'event_type': 'open',
							'timestamp': datetime.utcnow().isoformat(),
							'reason': f"signal_{signal.lower()}",
							'brick_time': brick_time,
							'brick_type': brick_type,
							**d,
						})

				time.sleep(poll_sec)
		finally:
			closed_details = self._close_managed_positions()
			for d in closed_details:
				self.event_signal.emit({
					'event_kind': 'trade',
					'event_type': 'close',
					'timestamp': datetime.utcnow().isoformat(),
					'reason': 'thread_finally',
					**d,
				})
			self.connector.disconnect()
			self.event_signal.emit({
				'event_kind': 'system',
				'event_type': 'disconnected',
				'timestamp': datetime.utcnow().isoformat(),
				'message': "Disconnected from MT5.",
			})
			self.status_signal.emit("Live stopped")


class MainWindow(QMainWindow):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("Renko Trading System (Transformer)")
		self.setGeometry(120, 120, 1100, 750)
		
		self.test_thread: RenkoTestThread = None
		self.live_thread: Optional[LiveRenkoThread] = None
		self.mt5_connector = None
		self.last_test_results: Optional[dict] = None
		self.live_db_path = os.path.join(os.path.dirname(__file__), "live_trading_logs.db")
		self.live_session_id: Optional[str] = None
		self.live_stats = {'bricks': 0, 'opened': 0, 'closed': 0, 'profit': 0.0}
		
		tabs = QTabWidget()
		tabs.addTab(self._create_testing_tab(), "Testing")
		tabs.addTab(self._create_live_tab(), "Live Trading (MT5)")
		tabs.addTab(self._create_live_analytics_tab(), "Live Analytics")
		
		wrap = QWidget()
		vl = QVBoxLayout()
		vl.addWidget(tabs)
		wrap.setLayout(vl)
		self.setCentralWidget(wrap)
		
		self.statusBar = QStatusBar()
		self.setStatusBar(self.statusBar)
		self._init_live_db()
	
	def _create_testing_tab(self) -> QWidget:
		w = QWidget()
		l = QVBoxLayout()
		
		# File selection
		fg = QGroupBox("Data")
		fl = QGridLayout()
		fl.addWidget(QLabel("CSV File:"), 0, 0)
		self.csv_line = QLineEdit()
		fl.addWidget(self.csv_line, 0, 1)
		btn_browse = QPushButton("Browse")
		btn_browse.clicked.connect(self._browse_csv)
		fl.addWidget(btn_browse, 0, 2)
		fg.setLayout(fl)
		l.addWidget(fg)
		
		# Parameters
		pg = QGroupBox("Parameters")
		pl = QGridLayout()
		
		pl.addWidget(QLabel("Brick Size:"), 0, 0)
		self.brick_size = QDoubleSpinBox()
		self.brick_size.setRange(0.00001, 100000.0)
		self.brick_size.setDecimals(5)
		self.brick_size.setValue(1.0)
		pl.addWidget(self.brick_size, 0, 1)
		
		pl.addWidget(QLabel("Initial Capital (USD):"), 1, 0)
		self.init_cap = QDoubleSpinBox()
		self.init_cap.setRange(10.0, 1_000_000.0)
		self.init_cap.setValue(1000.0)
		pl.addWidget(self.init_cap, 1, 1)
		
		pl.addWidget(QLabel("Lot Size per Trade:"), 2, 0)
		self.lot_size = QDoubleSpinBox()
		self.lot_size.setRange(0.01, 100.0)
		self.lot_size.setSingleStep(0.01)
		self.lot_size.setValue(0.10)
		pl.addWidget(self.lot_size, 2, 1)
		
		pl.addWidget(QLabel("Max Open Positions:"), 3, 0)
		self.max_pos = QSpinBox()
		self.max_pos.setRange(0, 100)
		self.max_pos.setValue(1)
		pl.addWidget(self.max_pos, 3, 1)
		
		pl.addWidget(QLabel("Point Size:"), 4, 0)
		self.point_size = QDoubleSpinBox()
		self.point_size.setRange(0.00000001, 1.0)
		self.point_size.setDecimals(8)
		self.point_size.setValue(0.0001)
		pl.addWidget(self.point_size, 4, 1)
		
		pl.addWidget(QLabel("Spread (pips):"), 5, 0)
		self.spread = QDoubleSpinBox()
		self.spread.setRange(0.0, 1000.0)
		self.spread.setValue(0.0)
		pl.addWidget(self.spread, 5, 1)
		
		pl.addWidget(QLabel("USD per point @ 0.01 lot:"), 6, 0)
		self.usd_per_point = QDoubleSpinBox()
		self.usd_per_point.setRange(0.0001, 1000.0)
		self.usd_per_point.setDecimals(4)
		self.usd_per_point.setValue(1.0)
		pl.addWidget(self.usd_per_point, 6, 1)
		
		# TP/SL
		self.enable_tp = QCheckBox("Enable Take Profit")
		self.enable_sl = QCheckBox("Enable Stop Loss")
		pl.addWidget(self.enable_tp, 7, 0)
		pl.addWidget(self.enable_sl, 7, 1)
		
		pl.addWidget(QLabel("TP (pips):"), 8, 0)
		self.tp_pips = QDoubleSpinBox()
		self.tp_pips.setRange(0.0, 100000.0)
		self.tp_pips.setValue(0.0)
		pl.addWidget(self.tp_pips, 8, 1)
		
		pl.addWidget(QLabel("SL (pips):"), 9, 0)
		self.sl_pips = QDoubleSpinBox()
		self.sl_pips.setRange(0.0, 100000.0)
		self.sl_pips.setValue(0.0)
		pl.addWidget(self.sl_pips, 9, 1)
		
		# Safety
		pl.addWidget(QLabel("Stop Price Threshold:"), 10, 0)
		self.stop_price = QDoubleSpinBox()
		self.stop_price.setRange(0.0, 10_000_000.0)
		self.stop_price.setValue(0.0)
		self.stop_price.setToolTip("If > 0, stop opening new trades when price reaches this level")
		pl.addWidget(self.stop_price, 10, 1)
		
		pl.addWidget(QLabel("Min Equity Cap (USD):"), 11, 0)
		self.min_eq = QDoubleSpinBox()
		self.min_eq.setRange(0.0, 10_000_000.0)
		self.min_eq.setValue(0.0)
		pl.addWidget(self.min_eq, 11, 1)
		
		pl.addWidget(QLabel("Max Equity Cap (USD):"), 12, 0)
		self.max_eq = QDoubleSpinBox()
		self.max_eq.setRange(0.0, 10_000_000.0)
		self.max_eq.setValue(0.0)
		pl.addWidget(self.max_eq, 12, 1)
		
		pg.setLayout(pl)
		l.addWidget(pg)
		
		# Run + chart + log
		btn_layout = QHBoxLayout()
		self.run_btn = QPushButton("Run Test")
		self.run_btn.clicked.connect(self._start_test)
		btn_layout.addWidget(self.run_btn)
		self.export_trades_btn = QPushButton("Export Trades CSV")
		self.export_trades_btn.clicked.connect(self._export_test_trades_csv)
		self.export_trades_btn.setEnabled(False)
		btn_layout.addWidget(self.export_trades_btn)
		l.addLayout(btn_layout)
		
		self.test_progress = QProgressBar()
		self.test_progress.setRange(0, 100)
		self.test_progress.setValue(0)
		l.addWidget(self.test_progress)
		self.test_progress_label = QLabel("Idle")
		l.addWidget(self.test_progress_label)
		
		# Chart (lazy init to avoid startup freezes on some Windows setups)
		self.figure = None
		self.ax = None
		self.canvas = None
		self._plot_available = True
		self.plot_container = QWidget()
		self.plot_layout = QVBoxLayout()
		self.plot_hint = QLabel("Chart will be initialized when test results are ready.")
		self.plot_layout.addWidget(self.plot_hint)
		self.plot_container.setLayout(self.plot_layout)
		l.addWidget(self.plot_container)
		
		# Log
		self.test_log = QTextEdit()
		self.test_log.setReadOnly(True)
		self.test_log.setFont(QFont("Courier", 9))
		l.addWidget(self.test_log)
		
		w.setLayout(l)
		return w
	
	def _ensure_plot_canvas(self):
		if self.canvas is not None:
			return
		try:
			from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
			from matplotlib.figure import Figure
		except Exception as e:
			self._plot_available = False
			if self.plot_hint is not None:
				self.plot_hint.setText(f"Chart unavailable (matplotlib import failed): {e}")
			return
		
		self.figure = Figure(figsize=(7, 4), dpi=100)
		self.ax = self.figure.add_subplot(111)
		self.canvas = FigureCanvas(self.figure)
		# Remove hint and attach canvas
		if self.plot_hint is not None:
			self.plot_layout.removeWidget(self.plot_hint)
			self.plot_hint.deleteLater()
			self.plot_hint = None
		self.plot_layout.addWidget(self.canvas)
	
	def _create_live_tab(self) -> QWidget:
		w = QWidget()
		l = QVBoxLayout()
		
		info = QLabel(
			"Live Trading via MT5\n"
			"- Uses Renko stream from MT5 OHLC data\n"
			"- On each new closed brick: close previous cycle positions, open next cycle by brick direction\n"
			"- Safety stops available (price/equity caps)\n"
		)
		l.addWidget(info)
		
		cfg = QGroupBox("Live Trading Settings")
		gl = QGridLayout()
		
		gl.addWidget(QLabel("Login:"), 0, 0)
		self.mt5_login = QLineEdit()
		gl.addWidget(self.mt5_login, 0, 1)
		
		gl.addWidget(QLabel("Password:"), 1, 0)
		self.mt5_password = QLineEdit()
		self.mt5_password.setEchoMode(QLineEdit.Password)
		gl.addWidget(self.mt5_password, 1, 1)
		
		gl.addWidget(QLabel("Server:"), 2, 0)
		self.mt5_server = QLineEdit()
		gl.addWidget(self.mt5_server, 2, 1)
		
		gl.addWidget(QLabel("Symbol:"), 3, 0)
		self.mt5_symbol = QLineEdit()
		self.mt5_symbol.setPlaceholderText("e.g., EURUSD")
		gl.addWidget(self.mt5_symbol, 3, 1)
		
		gl.addWidget(QLabel("Timeframe:"), 4, 0)
		self.mt5_timeframe = QLineEdit()
		self.mt5_timeframe.setText("M1")
		self.mt5_timeframe.setToolTip("Supported: M1, M5, M15, M30, H1, H4, D1")
		gl.addWidget(self.mt5_timeframe, 4, 1)
		
		gl.addWidget(QLabel("Renko Brick Size:"), 5, 0)
		self.mt5_brick_size = QDoubleSpinBox()
		self.mt5_brick_size.setRange(0.00001, 100000.0)
		self.mt5_brick_size.setDecimals(5)
		self.mt5_brick_size.setValue(1.0)
		gl.addWidget(self.mt5_brick_size, 5, 1)
		
		gl.addWidget(QLabel("Poll Interval (sec):"), 6, 0)
		self.mt5_poll_sec = QDoubleSpinBox()
		self.mt5_poll_sec.setRange(0.01, 1.0)
		self.mt5_poll_sec.setValue(1.0)
		gl.addWidget(self.mt5_poll_sec, 6, 1)
		
		gl.addWidget(QLabel("Lot Size:"), 7, 0)
		self.mt5_lot = QDoubleSpinBox()
		self.mt5_lot.setRange(0.01, 100.0)
		self.mt5_lot.setSingleStep(0.01)
		self.mt5_lot.setValue(0.10)
		gl.addWidget(self.mt5_lot, 7, 1)
		
		gl.addWidget(QLabel("Max Open Positions:"), 8, 0)
		self.mt5_max_pos = QSpinBox()
		self.mt5_max_pos.setRange(1, 100)
		self.mt5_max_pos.setValue(1)
		gl.addWidget(self.mt5_max_pos, 8, 1)
		
		gl.addWidget(QLabel("Point Size:"), 9, 0)
		self.mt5_point_size = QDoubleSpinBox()
		self.mt5_point_size.setRange(0.00000001, 1.0)
		self.mt5_point_size.setDecimals(8)
		self.mt5_point_size.setValue(0.0001)
		gl.addWidget(self.mt5_point_size, 9, 1)
		
		self.mt5_enable_tp = QCheckBox("Enable TP")
		self.mt5_enable_sl = QCheckBox("Enable SL")
		gl.addWidget(self.mt5_enable_tp, 10, 0)
		gl.addWidget(self.mt5_enable_sl, 10, 1)
		
		gl.addWidget(QLabel("TP (pips):"), 11, 0)
		self.mt5_tp = QDoubleSpinBox()
		self.mt5_tp.setRange(0.0, 100000.0)
		gl.addWidget(self.mt5_tp, 11, 1)
		
		gl.addWidget(QLabel("SL (pips):"), 12, 0)
		self.mt5_sl = QDoubleSpinBox()
		self.mt5_sl.setRange(0.0, 100000.0)
		gl.addWidget(self.mt5_sl, 12, 1)
		
		gl.addWidget(QLabel("Stop Price Threshold:"), 13, 0)
		self.mt5_stop_price = QDoubleSpinBox()
		self.mt5_stop_price.setRange(0.0, 10_000_000.0)
		self.mt5_stop_price.setValue(0.0)
		gl.addWidget(self.mt5_stop_price, 13, 1)
		
		gl.addWidget(QLabel("Min Equity Cap (USD):"), 14, 0)
		self.mt5_min_eq = QDoubleSpinBox()
		self.mt5_min_eq.setRange(0.0, 10_000_000.0)
		self.mt5_min_eq.setValue(0.0)
		gl.addWidget(self.mt5_min_eq, 14, 1)
		
		gl.addWidget(QLabel("Max Equity Cap (USD):"), 15, 0)
		self.mt5_max_eq = QDoubleSpinBox()
		self.mt5_max_eq.setRange(0.0, 10_000_000.0)
		self.mt5_max_eq.setValue(0.0)
		gl.addWidget(self.mt5_max_eq, 15, 1)
		
		cfg.setLayout(gl)
		l.addWidget(cfg)
		
		self.live_log = QTextEdit()
		self.live_log.setReadOnly(True)
		self.live_log.setFont(QFont("Courier", 9))
		l.addWidget(self.live_log)
		
		btns = QHBoxLayout()
		self.btn_live_start = QPushButton("Start Live")
		self.btn_live_start.clicked.connect(self._start_live)
		btns.addWidget(self.btn_live_start)
		
		self.btn_live_stop = QPushButton("Stop")
		self.btn_live_stop.clicked.connect(self._stop_live)
		btns.addWidget(self.btn_live_stop)
		
		l.addLayout(btns)
		
		self.live_log.append("MT5 connector will be loaded when you click Start Live.")
		w.setLayout(l)
		return w

	def _create_live_analytics_tab(self) -> QWidget:
		w = QWidget()
		l = QVBoxLayout()
		
		self.stats_label = QLabel("No live session yet.")
		l.addWidget(self.stats_label)
		
		btns = QHBoxLayout()
		self.btn_export_live_csv = QPushButton("Export Current Session CSV")
		self.btn_export_live_csv.clicked.connect(self._export_live_session_csv)
		btns.addWidget(self.btn_export_live_csv)
		self.btn_refresh_live_stats = QPushButton("Refresh")
		self.btn_refresh_live_stats.clicked.connect(self._refresh_live_analytics)
		btns.addWidget(self.btn_refresh_live_stats)
		l.addLayout(btns)
		
		l.addWidget(QLabel("Brick Events"))
		self.bricks_table = QTableWidget()
		self.bricks_table.setColumnCount(6)
		self.bricks_table.setHorizontalHeaderLabels(["Time", "Brick #", "Brick Time", "Type", "Open", "Close"])
		l.addWidget(self.bricks_table)
		
		l.addWidget(QLabel("Trade Events"))
		self.trades_table = QTableWidget()
		self.trades_table.setColumnCount(11)
		self.trades_table.setHorizontalHeaderLabels(
			["Time", "Event", "Ticket", "Center ID", "Symbol", "Dir", "Volume", "Open", "Close", "Profit", "Reason"]
		)
		l.addWidget(self.trades_table)
		
		w.setLayout(l)
		return w

	def _init_live_db(self):
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		cur.execute(
			"""CREATE TABLE IF NOT EXISTS live_sessions(
				session_id TEXT PRIMARY KEY,
				start_time TEXT,
				end_time TEXT,
				symbol TEXT,
				timeframe TEXT,
				brick_size REAL,
				config_json TEXT
			)"""
		)
		cur.execute(
			"""CREATE TABLE IF NOT EXISTS live_bricks(
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				session_id TEXT,
				ts TEXT,
				brick_index INTEGER,
				brick_time TEXT,
				brick_type TEXT,
				brick_open REAL,
				brick_close REAL,
				total_bricks INTEGER
			)"""
		)
		cur.execute(
			"""CREATE TABLE IF NOT EXISTS live_trades(
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				session_id TEXT,
				ts TEXT,
				event_type TEXT,
				ticket INTEGER,
				center_id TEXT,
				symbol TEXT,
				direction TEXT,
				volume REAL,
				price_open REAL,
				price_close REAL,
				tp REAL,
				sl REAL,
				profit REAL,
				reason TEXT,
				brick_time TEXT,
				brick_type TEXT
			)"""
		)
		# Backward-compatible migration for older DBs.
		cur.execute("PRAGMA table_info(live_trades)")
		cols = [row[1] for row in cur.fetchall()]
		if "center_id" not in cols:
			cur.execute("ALTER TABLE live_trades ADD COLUMN center_id TEXT")
		cur.execute(
			"""CREATE TABLE IF NOT EXISTS live_system_events(
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				session_id TEXT,
				ts TEXT,
				event_type TEXT,
				message TEXT,
				payload_json TEXT
			)"""
		)
		conn.commit()
		conn.close()
	
	def _browse_csv(self):
		path, _ = QFileDialog.getOpenFileName(self, "Select CSV", "", "CSV/TXT Files (*.csv *.txt)")
		if path:
			self.csv_line.setText(path)
	
	def _start_test(self):
		if not self.csv_line.text() or not os.path.exists(self.csv_line.text()):
			QMessageBox.warning(self, "Error", "Select a valid CSV file.")
			return
		
		bt_cfg = {
			'initial_capital': self.init_cap.value(),
			'lot_size': self.lot_size.value(),
			'max_open_positions': self.max_pos.value(),
			'point_size': self.point_size.value(),
			'spread_pips': self.spread.value(),
			'usd_per_point_for_0_01_lot': self.usd_per_point.value(),
			'enable_tp': self.enable_tp.isChecked(),
			'enable_sl': self.enable_sl.isChecked(),
			'take_profit_pips': self.tp_pips.value(),
			'stop_loss_pips': self.sl_pips.value(),
			'stop_price_threshold': self.stop_price.value() if self.stop_price.value() > 0 else None,
			'min_equity_cap': self.min_eq.value() if self.min_eq.value() > 0 else None,
			'max_equity_cap': self.max_eq.value() if self.max_eq.value() > 0 else None,
		}
		self.test_log.clear()
		self.test_progress.setValue(0)
		self.test_progress_label.setText("Starting...")
		self.test_thread = RenkoTestThread(self.csv_line.text(), self.brick_size.value(), bt_cfg)
		self.test_thread.log_signal.connect(self.test_log.append)
		self.test_thread.progress_signal.connect(self._update_test_progress)
		self.test_thread.finished_signal.connect(self._on_test_finished)
		self.test_thread.start()
		self.run_btn.setEnabled(False)
		self.statusBar.showMessage("Test running...")
	
	def _update_test_progress(self, percent: int, message: str):
		self.test_progress.setValue(max(0, min(100, percent)))
		self.test_progress_label.setText(message)
	
	def _on_test_finished(self, success: bool, results: dict, bricks: list):
		self.run_btn.setEnabled(True)
		if not success:
			self.last_test_results = None
			self.export_trades_btn.setEnabled(False)
			QMessageBox.critical(self, "Error", f"Test failed: {results.get('error')}")
			self.statusBar.showMessage("Test failed")
			self.test_progress_label.setText("Failed")
			return
		
		self.last_test_results = results
		self.export_trades_btn.setEnabled(True)
		metrics = results['metrics']
		self.test_log.append("\n=== RESULTS ===")
		for k, v in metrics.items():
			if isinstance(v, float):
				self.test_log.append(f"{k}: {v:.6f}")
			else:
				self.test_log.append(f"{k}: {v}")
		
		# Plot renko bricks
		self._plot_bricks(bricks)
		self.statusBar.showMessage("Test complete")
		self.test_progress.setValue(100)
		self.test_progress_label.setText("Completed")
	
	def _export_test_trades_csv(self):
		if not self.last_test_results or 'trades' not in self.last_test_results:
			QMessageBox.warning(self, "No Results", "No completed test trades to export yet.")
			return
		
		trades = self.last_test_results.get('trades', [])
		if not trades:
			QMessageBox.information(self, "No Trades", "Backtest completed but no trades were opened.")
			return
		
		default_name = "backtest_trades.csv"
		file_path, _ = QFileDialog.getSaveFileName(
			self,
			"Export Backtest Trades CSV",
			default_name,
			"CSV Files (*.csv)"
		)
		if not file_path:
			return
		
		try:
			fieldnames = [
				'trade_id',
				'entry_time', 'exit_time', 'direction',
				'entry_price', 'exit_price', 'lot_size',
				'pnl_usd', 'notes'
			]
			with open(file_path, mode='w', newline='', encoding='utf-8') as f:
				writer = csv.DictWriter(f, fieldnames=fieldnames)
				writer.writeheader()
				for i, t in enumerate(trades, start=1):
					writer.writerow({
						'trade_id': i,
						'entry_time': t.get('entry_time', ''),
						'exit_time': t.get('exit_time', ''),
						'direction': t.get('direction', ''),
						'entry_price': t.get('entry_price', ''),
						'exit_price': t.get('exit_price', ''),
						'lot_size': t.get('lot_size', ''),
						'pnl_usd': t.get('pnl_usd', ''),
						'notes': t.get('notes', ''),
					})
			
			self.statusBar.showMessage(f"Trades exported: {file_path}", 4000)
			self.test_log.append(f"[EXPORT] Trades CSV saved: {file_path}")
			QMessageBox.information(self, "Export Complete", f"Saved {len(trades)} trades to:\n{file_path}")
		except Exception as e:
			QMessageBox.critical(self, "Export Error", f"Failed to export CSV:\n{e}")
	
	def _plot_bricks(self, bricks: list):
		self._ensure_plot_canvas()
		if not self._plot_available or self.canvas is None or self.ax is None:
			return
		self.ax.clear()
		if not bricks:
			self.canvas.draw()
			return
		
		ys = []
		colors = []
		for i, b in enumerate(bricks):
			ys.append([b['Open'], b['Close']])
			colors.append('g' if b['Type'] == 'Up' else 'r')
		
		# Simple vertical lines per brick
		for i, b in enumerate(bricks):
			o = b['Open']
			c = b['Close']
			self.ax.plot([i, i], [o, c], color=('g' if b['Type'] == 'Up' else 'r'), linewidth=3)
		self.ax.set_title("Renko Bricks")
		self.ax.set_xlabel("Brick #")
		self.ax.set_ylabel("Price")
		self.figure.tight_layout()
		self.canvas.draw()
	
	def _start_live(self):
		global MT5_AVAILABLE
		if self.mt5_connector is None:
			try:
				MT5Connector = self._load_mt5_connector_class()
				self.mt5_connector = MT5Connector()
				MT5_AVAILABLE = True
			except Exception as e:
				self.live_log.append(f"MT5 not available: {e}")
				self.live_log.append(
					"Install/enable MetaTrader5 package and ensure DP_O/mt5/mt5_connector.py exists."
				)
				return
		if self.live_thread is not None and self.live_thread.isRunning():
			QMessageBox.information(self, "Info", "Live trading is already running.")
			return
		
		login = self.mt5_login.text().strip()
		password = self.mt5_password.text()
		server = self.mt5_server.text().strip()
		symbol = self.mt5_symbol.text().strip()
		timeframe = self.mt5_timeframe.text().strip().upper()
		
		if not login or not password or not server or not symbol:
			QMessageBox.warning(self, "Error", "Fill login, password, server, and symbol.")
			return
		
		if timeframe not in {"M1", "M5", "M15", "M30", "H1", "H4", "D1"}:
			QMessageBox.warning(self, "Error", "Invalid timeframe. Use M1/M5/M15/M30/H1/H4/D1.")
			return
		
		cfg = {
			'login': int(login),
			'password': password,
			'server': server,
			'symbol': symbol,
			'timeframe': timeframe,
			'brick_size': self.mt5_brick_size.value(),
			'poll_sec': self.mt5_poll_sec.value(),
			'lot_size': self.mt5_lot.value(),
			'max_open_positions': self.mt5_max_pos.value(),
			'point_size': self.mt5_point_size.value(),
			'enable_tp': self.mt5_enable_tp.isChecked(),
			'enable_sl': self.mt5_enable_sl.isChecked(),
			'tp_pips': self.mt5_tp.value(),
			'sl_pips': self.mt5_sl.value(),
			'stop_price_threshold': self.mt5_stop_price.value() if self.mt5_stop_price.value() > 0 else None,
			'min_equity_cap': self.mt5_min_eq.value() if self.mt5_min_eq.value() > 0 else None,
			'max_equity_cap': self.mt5_max_eq.value() if self.mt5_max_eq.value() > 0 else None,
		}
		self.live_session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
		self.live_stats = {'bricks': 0, 'opened': 0, 'closed': 0, 'profit': 0.0}
		self._create_live_session(cfg)
		
		self.live_thread = LiveRenkoThread(self.mt5_connector, cfg)
		self.live_thread.log_signal.connect(self.live_log.append)
		self.live_thread.status_signal.connect(self.statusBar.showMessage)
		self.live_thread.event_signal.connect(self._on_live_event)
		self.live_thread.finished.connect(self._on_live_finished)
		self.live_thread.start()
		self.live_log.append("Starting live Renko trading...")
		self.btn_live_start.setEnabled(False)

	def _load_mt5_connector_class(self):
		# First attempt normal package import.
		try:
			from DP_O.mt5.mt5_connector import MT5Connector
			return MT5Connector
		except Exception:
			pass
		
		# Fallback: ensure project root is on sys.path, then retry package import.
		project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
		if project_root not in sys.path:
			sys.path.insert(0, project_root)
		try:
			from DP_O.mt5.mt5_connector import MT5Connector
			return MT5Connector
		except Exception:
			pass
		
		# Final fallback: direct file import by path.
		connector_path = os.path.join(project_root, "DP_O", "mt5", "mt5_connector.py")
		if not os.path.exists(connector_path):
			raise ModuleNotFoundError(f"Connector not found at: {connector_path}")
		
		spec = importlib.util.spec_from_file_location("dp_o_mt5_connector", connector_path)
		if spec is None or spec.loader is None:
			raise ImportError(f"Could not load module spec from: {connector_path}")
		module = importlib.util.module_from_spec(spec)
		spec.loader.exec_module(module)
		if not hasattr(module, "MT5Connector"):
			raise ImportError("MT5Connector class not found in mt5_connector.py")
		return module.MT5Connector
	
	def _stop_live(self):
		if self.live_thread is not None and self.live_thread.isRunning():
			self.live_log.append("Stopping live trading...")
			self.live_thread.stop()
		else:
			self.live_log.append("Live trading is not running.")
	
	def _on_live_finished(self):
		self.btn_live_start.setEnabled(True)
		self.live_log.append("Live trading thread finished.")
		self._close_live_session()
		self._refresh_live_analytics()

	def _create_live_session(self, cfg: Dict):
		if not self.live_session_id:
			return
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		cur.execute(
			"""INSERT OR REPLACE INTO live_sessions
			   (session_id, start_time, end_time, symbol, timeframe, brick_size, config_json)
			   VALUES (?, ?, NULL, ?, ?, ?, ?)""",
			(
				self.live_session_id,
				datetime.utcnow().isoformat(),
				cfg.get('symbol'),
				cfg.get('timeframe'),
				cfg.get('brick_size'),
				json.dumps(cfg),
			)
		)
		conn.commit()
		conn.close()

	def _close_live_session(self):
		if not self.live_session_id:
			return
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		cur.execute(
			"UPDATE live_sessions SET end_time=? WHERE session_id=?",
			(datetime.utcnow().isoformat(), self.live_session_id)
		)
		conn.commit()
		conn.close()

	def _on_live_event(self, event: dict):
		if not self.live_session_id:
			return
		kind = event.get('event_kind')
		ts = event.get('timestamp', datetime.utcnow().isoformat())
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		if kind == 'brick':
			cur.execute(
				"""INSERT INTO live_bricks
				   (session_id, ts, brick_index, brick_time, brick_type, brick_open, brick_close, total_bricks)
				   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
				(
					self.live_session_id, ts, event.get('brick_index'), event.get('brick_time'),
					event.get('brick_type'), event.get('brick_open'), event.get('brick_close'),
					event.get('total_bricks')
				)
			)
			self.live_stats['bricks'] += 1
		elif kind == 'trade':
			cur.execute(
				"""INSERT INTO live_trades
				   (session_id, ts, event_type, ticket, center_id, symbol, direction, volume, price_open, price_close, tp, sl, profit, reason, brick_time, brick_type)
				   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
				(
					self.live_session_id, ts, event.get('event_type'), event.get('ticket'), event.get('center_id'),
					event.get('symbol'),
					event.get('direction'), event.get('volume'),
					event.get('price_open'), event.get('price_close'),
					event.get('tp'), event.get('sl'), event.get('profit'), event.get('reason'),
					event.get('brick_time'), event.get('brick_type')
				)
			)
			if event.get('event_type') == 'open':
				self.live_stats['opened'] += 1
			elif event.get('event_type') == 'close':
				self.live_stats['closed'] += 1
				self.live_stats['profit'] += float(event.get('profit') or 0.0)
		else:
			cur.execute(
				"""INSERT INTO live_system_events (session_id, ts, event_type, message, payload_json)
				   VALUES (?, ?, ?, ?, ?)""",
				(
					self.live_session_id, ts, event.get('event_type'),
					event.get('message'), json.dumps(event)
				)
			)
		conn.commit()
		conn.close()
		self._refresh_live_stats_label()
		self._refresh_live_analytics()

	def _refresh_live_stats_label(self):
		if not self.live_session_id:
			self.stats_label.setText("No live session yet.")
			return
		opened = self.live_stats.get('opened', 0)
		closed = self.live_stats.get('closed', 0)
		wins = 0
		if self.live_session_id:
			conn = sqlite3.connect(self.live_db_path)
			cur = conn.cursor()
			cur.execute(
				"SELECT COUNT(*) FROM live_trades WHERE session_id=? AND event_type='close' AND profit > 0",
				(self.live_session_id,)
			)
			row = cur.fetchone()
			wins = int(row[0]) if row else 0
			conn.close()
		win_rate = (wins / closed * 100.0) if closed > 0 else 0.0
		self.stats_label.setText(
			f"Session: {self.live_session_id} | Bricks: {self.live_stats['bricks']} | "
			f"Opened: {opened} | Closed: {closed} | Win rate: {win_rate:.2f}% | "
			f"Realized profit: {self.live_stats['profit']:.2f}"
		)

	def _refresh_live_analytics(self):
		if not self.live_session_id:
			return
		# Load only from the beginning of current day (00:00 or 01:00) to avoid importing an ever-growing history.
		now = datetime.utcnow()
		day_start = None
		for hour in (0, 1):
			c = now.replace(hour=hour, minute=0, second=0, microsecond=0)
			if c <= now:
				day_start = c
		day_start = day_start or now.replace(hour=0, minute=0, second=0, microsecond=0)
		day_start_iso = day_start.isoformat()
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		cur.execute(
			"""SELECT ts, brick_index, brick_time, brick_type, brick_open, brick_close
			   FROM live_bricks
			   WHERE session_id=? AND ts >= ?
			   ORDER BY id DESC""",
			(self.live_session_id, day_start_iso)
		)
		bricks = cur.fetchall()
		self.bricks_table.setRowCount(len(bricks))
		for r, row in enumerate(bricks):
			for c, val in enumerate(row):
				self.bricks_table.setItem(r, c, QTableWidgetItem("" if val is None else str(val)))
		
		cur.execute(
			"""SELECT ts, event_type, ticket, center_id, symbol, direction, volume, price_open, price_close, profit, reason
			   FROM live_trades
			   WHERE session_id=? AND ts >= ?
			   ORDER BY id DESC""",
			(self.live_session_id, day_start_iso)
		)
		trades = cur.fetchall()
		self.trades_table.setRowCount(len(trades))
		for r, row in enumerate(trades):
			for c, val in enumerate(row):
				self.trades_table.setItem(r, c, QTableWidgetItem("" if val is None else str(val)))
		conn.close()
		self._refresh_live_stats_label()

	def _export_live_session_csv(self):
		if not self.live_session_id:
			QMessageBox.warning(self, "No Session", "No live session to export.")
			return
		default_name = f"live_session_{self.live_session_id}.csv"
		file_path, _ = QFileDialog.getSaveFileName(
			self,
			"Export Live Session CSV",
			default_name,
			"CSV Files (*.csv)"
		)
		if not file_path:
			return
		conn = sqlite3.connect(self.live_db_path)
		cur = conn.cursor()
		cur.execute(
			"""SELECT ts, 'brick' AS row_type, brick_index, brick_time, brick_type,
			          brick_open, brick_close, NULL AS center_id, NULL AS ticket, NULL AS symbol, NULL AS direction,
			          NULL AS volume, NULL AS price_open, NULL AS price_close, NULL AS profit, NULL AS reason
			   FROM live_bricks WHERE session_id=?
			   UNION ALL
			   SELECT ts, 'trade' AS row_type, NULL, brick_time, brick_type,
			          NULL, NULL, center_id, ticket, symbol, direction, volume, price_open, price_close, profit, reason
			   FROM live_trades WHERE session_id=?
			   UNION ALL
			   SELECT ts, 'system' AS row_type, NULL, NULL, event_type,
			          NULL, NULL, NULL AS center_id, NULL AS ticket, NULL AS symbol, NULL AS direction,
			          NULL AS volume, NULL AS price_open, NULL AS price_close, NULL AS profit, message AS reason
			   FROM live_system_events WHERE session_id=?
			   ORDER BY ts""",
			(self.live_session_id, self.live_session_id, self.live_session_id)
		)
		rows = cur.fetchall()
		conn.close()
		with open(file_path, mode='w', newline='', encoding='utf-8') as f:
			writer = csv.writer(f)
			writer.writerow([
				'timestamp', 'row_type', 'brick_index', 'brick_time', 'brick_type_or_event',
				'brick_open', 'brick_close', 'center_id', 'ticket', 'symbol', 'direction',
				'volume', 'price_open', 'price_close', 'profit', 'reason_or_message'
			])
			writer.writerows(rows)
		self.live_log.append(f"[EXPORT] Live session CSV saved: {file_path}")
		QMessageBox.information(self, "Export Complete", f"Saved session CSV:\n{file_path}")


def main():
	try:
		app = QApplication(sys.argv)
		win = MainWindow()
		win.show()
		sys.exit(app.exec_())
	except Exception:
		err = traceback.format_exc()
		try:
			log_path = os.path.join(os.path.dirname(__file__), "ui_crash.log")
			with open(log_path, "w", encoding="utf-8") as f:
				f.write(err)
		except Exception:
			pass
		print(err, flush=True)
		raise


if __name__ == "__main__":
	main()

