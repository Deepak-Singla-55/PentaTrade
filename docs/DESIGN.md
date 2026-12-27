# PentaTrade | Design, limitations and AI use

**Question.** Can five signals identify when to hold one NSE stock while keeping losses manageable? The simulator uses daily RELIANCE.NS history and starts each partition with ₹100,000.

| Factor | Weight | Reason for including it |
|---|---:|---|
| Moving averages | 25% | Compare recent price direction with the slower trend. |
| RSI | 20% | Measure whether gains outweigh losses. |
| MACD | 25% | Detect changes in trend strength through the histogram. |
| ATR regime | 10% | Reduce enthusiasm when volatility rises relative to recent history. |
| Volume-weighted trend consistency | 20% | Test whether heavier trading supports repeated directional closes. |

The custom factor starts with a question. Should a quiet up day count as much as a high-volume down day? Weight each closing direction by volume relative to its trailing 20-day mean, capped between 0.25 and 3. Divide the last 20 weighted directions by their total weight and multiply by 100. This is a project-specific combination of familiar ideas. Independent novelty remains unverified.

**From signal to trade.** Each score lies between −100 and +100. Buy at +20 or higher, sell at −20 or lower and otherwise place no signal order. Use the next open. Size whole shares for a 2% loss at the tighter of 5% or twice ATR, including costs and a 95% capital cap. Take profit at 12%. Pause entries after an 8% monthly gain. A 15% closing drawdown halts entries and schedules an exit.

**Evidence and limits.** Development returned +6.47%. Removing moving averages improved return by 7.92 percentage points. Removing volume consistency reduced it by 0.50 points. All four final trades lost money. The previously evaluated final period returned −4.58%. No month hit the target. Gaps can exceed planned losses. Daily bars cannot establish every fill sequence. One stock keeps attribution understandable. Shorting, leverage, live orders and intraday forecasts were excluded to avoid borrow, financing and execution assumptions unsupported by these data.

**AI log.** Google Antigravity assisted development. Codex reviewed code, tests and reports. The earlier implementation omitted stop execution costs from sizing and let later lows override opening target gaps. The review corrected both, added ledger checks and rejected tuning to the known test results. See [AI log](AI_LOG.md).
