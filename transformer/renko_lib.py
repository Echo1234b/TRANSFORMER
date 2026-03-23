import numpy as np

def calculate_renko(
    prices_high,
    prices_low,
    prices_close,
    dates,
    brick_size,
    max_bricks=100000,
    progress_callback=None,
    progress_every=5000,
    initial_anchor_price=None,
):
    """
    Transforms price data into Renko bricks using strictly High and Low prices.
    """
    if brick_size <= 0 or len(prices_high) == 0:
        return []

    renko_bricks = []
    # Initial state anchor:
    # - If provided, use caller-supplied anchor price (e.g., MT5 session start price)
    # - Else fallback to first bar high/low midpoint
    anchor_price = initial_anchor_price
    if anchor_price is None:
        anchor_price = (prices_high[0] + prices_low[0]) / 2
    last_brick_close = (anchor_price // brick_size) * brick_size
    last_trend = 0  # 0: None, 1: Up, -1: Down

    total_bars = len(prices_high)
    for i in range(total_bars):
        current_date = dates[i]
        curr_high = prices_high[i]
        curr_low = prices_low[i]
        
        # Decide order and targets: 
        # For High/Low only logic, we check if High triggers an UP move 
        # and if Low triggers a DOWN move.
        
        # Standard approach: Process in a sequence that favors the previous trend 
        # to avoid artificial reversals if both High and Low could form bricks.
        if last_trend >= 0:
            targets = [('Up', curr_high), ('Down', curr_low)]
        else:
            targets = [('Down', curr_low), ('Up', curr_high)]

        for direction, target in targets:
            while len(renko_bricks) < max_bricks:
                made_brick = False
                
                if last_trend == 0:
                    if target >= last_brick_close + brick_size:
                        new_close = last_brick_close + brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Up'})
                        last_brick_close = new_close
                        last_trend = 1
                        made_brick = True
                    elif target <= last_brick_close - brick_size:
                        new_close = last_brick_close - brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Down'})
                        last_brick_close = new_close
                        last_trend = -1
                        made_brick = True
                
                elif last_trend == 1:
                    # Up trend: High can make UP bricks, Low can make DOWN reversals
                    if direction == 'Up' and target >= last_brick_close + brick_size:
                        new_close = last_brick_close + brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Up'})
                        last_brick_close = new_close
                        made_brick = True
                    elif direction == 'Down' and target <= last_brick_close - (2 * brick_size):
                        new_close = last_brick_close - brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Down'})
                        last_brick_close = new_close
                        last_trend = -1
                        made_brick = True
                    else:
                        break
                
                elif last_trend == -1:
                    # Down trend: Low can make DOWN bricks, High can make UP reversals
                    if direction == 'Down' and target <= last_brick_close - brick_size:
                        new_close = last_brick_close - brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Down'})
                        last_brick_close = new_close
                        made_brick = True
                    elif direction == 'Up' and target >= last_brick_close + (2 * brick_size):
                        new_close = last_brick_close + brick_size
                        renko_bricks.append({'Date': current_date, 'Open': last_brick_close, 'Close': new_close, 'Type': 'Up'})
                        last_brick_close = new_close
                        last_trend = 1
                        made_brick = True
                    else:
                        break
                
                if not made_brick:
                    break
            
            if len(renko_bricks) >= max_bricks:
                break
        
        if len(renko_bricks) >= max_bricks:
            break
        
        if progress_callback is not None and (i % max(1, progress_every) == 0):
            try:
                progress_callback(i, total_bars, len(renko_bricks))
            except Exception:
                pass

    if progress_callback is not None:
        try:
            progress_callback(total_bars, total_bars, len(renko_bricks))
        except Exception:
            pass
    return renko_bricks

if __name__ == "__main__":
    # Test
    h = np.array([10, 11.5, 12.5, 11.5, 10.5, 8.5, 7.5, 8.5, 10.5, 12.5])
    l = np.array([9.5, 10.5, 11.5, 10.5, 9.5, 7.5, 6.5, 7.5, 9.5, 11.5])
    c = np.array([10, 11, 12, 11, 10, 8, 7, 8, 10, 12])
    d = np.arange(10)
    bricks = calculate_renko(h, l, c, d, 1)
    for b in bricks:
        print(b)
