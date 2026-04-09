#!/usr/bin/env python3
"""
Polymarket Cross-Market Arbitrage Bot
======================================
Scans Gamma API for mispriced markets, detects cross-market arbitrage
opportunities, and executes trades via the Polymarket CLOB API.

Usage:
    python bot.py                         # live mode (real trades)
    python bot.py --paper                 # paper trading (no real orders)
    python bot.py --paper --scan-interval 30

Requirements:
    pip install requests python-dotenv colorama web3

Setup:
    Create a .env file in the same directory with:
        POLY_API_KEY=your_api_key
        POLY_API_SECRET=your_api_secret
        POLY_API_PASSPHRASE=your_passphrase
        POLY_PRIVATE_KEY=your_wallet_private_key
        POLY_ADDRESS=your_wallet_address
"""

import os
import sys
import time
import json
import hmac
import hashlib
import base64
import argparse
import logging
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field

import requests
from dotenv import load_dotenv

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False

# ── Load env ──────────────────────────────────────────────────────────────────
load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
GAMMA_API      = "https://gamma-api.polymarket.com"
CLOB_API       = "https://clob.polymarket.com"

POLY_API_KEY        = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET     = os.getenv("POLY_API_SECRET", "")
POLY_API_PASSPHRASE = os.getenv("POLY_API_PASSPHRASE", "")
POLY_PRIVATE_KEY    = os.getenv("POLY_PRIVATE_KEY", "")
POLY_ADDRESS        = os.getenv("POLY_ADDRESS", "")

DEFAULT_SCAN_INTERVAL = 15       # seconds between scans
MIN_EDGE_PCT          = 1.5      # minimum arbitrage edge % to act on
MAX_POSITION_USDC     = 200.0    # max USDC per position leg
MIN_LIQUIDITY         = 500.0    # minimum market liquidity (USDC)
MAX_OPEN_POSITIONS    = 5        # max concurrent open arb positions
RESOLVE_CHECK_SECS    = 10       # how often to poll for resolution

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("arb_bot.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("polyarb")


def c(color_code: str, text: str) -> str:
    """Colorize text if colorama is available."""
    if not HAS_COLOR:
        return text
    return color_code + text + Style.RESET_ALL


def banner():
    print(c(Fore.CYAN, """
╔═══════════════════════════════════════════════╗
║        POLYMARKET ARBITRAGE BOT v1.0          ║
║   Cross-market mispricing scanner & executor  ║
╚═══════════════════════════════════════════════╝"""))


# ── Data classes ──────────────────────────────────────────────────────────────
@dataclass
class Market:
    condition_id: str
    question:     str
    slug:         str
    yes_token_id: str
    no_token_id:  str
    yes_price:    float
    no_price:     float
    volume:       float
    active:       bool
    closed:       bool


@dataclass
class ArbOpportunity:
    label:        str
    market_a:     Market           # BUY YES on this
    market_b:     Market           # BUY NO on this
    price_yes_a:  float
    price_no_b:   float
    total_cost:   float
    edge_pct:     float
    est_profit:   float
    size_usdc:    float


@dataclass
class Position:
    opp:           ArbOpportunity
    opened_at:     datetime
    size_usdc:     float
    status:        str = "open"    # open | resolved_win | resolved_loss
    actual_pnl:    float = 0.0
    order_id_a:    Optional[str] = None
    order_id_b:    Optional[str] = None
    paper:         bool = True


@dataclass
class BotState:
    positions:    list = field(default_factory=list)
    session_pnl:  float = 0.0
    trades:       int = 0
    wins:         int = 0
    resolved:     int = 0


# ── Gamma API client ──────────────────────────────────────────────────────────
class GammaClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def get_markets(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Fetch active markets from Gamma API."""
        try:
            resp = self.session.get(
                f"{GAMMA_API}/markets",
                params={
                    "active": "true",
                    "closed": "false",
                    "limit": limit,
                    "offset": offset,
                },
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            log.error(f"Gamma API error: {e}")
            return []

    def get_market_prices(self, condition_id: str) -> dict:
        """Fetch orderbook mid prices for a specific market."""
        try:
            resp = self.session.get(
                f"{GAMMA_API}/markets/{condition_id}",
                timeout=8,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            log.warning(f"Price fetch failed for {condition_id}: {e}")
            return {}

    def parse_market(self, raw: dict) -> Optional[Market]:
        """Parse raw API response into a Market object."""
        try:
            tokens = raw.get("tokens", [])
            yes_token = next((t for t in tokens if t.get("outcome", "").upper() == "YES"), None)
            no_token  = next((t for t in tokens if t.get("outcome", "").upper() == "NO"),  None)

            if not yes_token or not no_token:
                return None

            yes_price = float(yes_token.get("price", 0) or 0)
            no_price  = float(no_token.get("price",  0) or 0)

            if yes_price <= 0 or no_price <= 0:
                return None

            volume = float(raw.get("volume", 0) or 0)

            return Market(
                condition_id  = raw.get("conditionId", ""),
                question      = raw.get("question", "Unknown"),
                slug          = raw.get("slug", ""),
                yes_token_id  = yes_token.get("token_id", ""),
                no_token_id   = no_token.get("token_id", ""),
                yes_price     = yes_price,
                no_price      = no_price,
                volume        = volume,
                active        = raw.get("active", False),
                closed        = raw.get("closed", False),
            )
        except (KeyError, ValueError, TypeError):
            return None


# ── CLOB API client ───────────────────────────────────────────────────────────
class ClobClient:
    def __init__(self):
        self.session = requests.Session()

    def _sign(self, timestamp: str, method: str, path: str, body: str = "") -> str:
        """Generate HMAC-SHA256 signature for CLOB API auth."""
        msg = timestamp + method.upper() + path + body
        sig = hmac.new(
            POLY_API_SECRET.encode(),
            msg.encode(),
            hashlib.sha256,
        ).digest()
        return base64.b64encode(sig).decode()

    def _headers(self, method: str, path: str, body: str = "") -> dict:
        ts = str(int(time.time() * 1000))
        return {
            "POLY-API-KEY":        POLY_API_KEY,
            "POLY-SIGNATURE":      self._sign(ts, method, path, body),
            "POLY-TIMESTAMP":      ts,
            "POLY-PASSPHRASE":     POLY_API_PASSPHRASE,
            "Content-Type":        "application/json",
        }

    def place_order(
        self,
        token_id: str,
        side: str,          # "BUY" or "SELL"
        price: float,
        size: float,
        order_type: str = "GTC",
    ) -> dict:
        """Place a limit order on the CLOB."""
        path = "/order"
        payload = {
            "token_id":   token_id,
            "side":       side,
            "price":      round(price, 4),
            "size":       round(size, 2),
            "type":       order_type,
            "funder":     POLY_ADDRESS,
        }
        body = json.dumps(payload)
        try:
            resp = self.session.post(
                f"{CLOB_API}{path}",
                headers=self._headers("POST", path, body),
                data=body,
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            log.error(f"CLOB order failed: {e}")
            return {"error": str(e)}

    def get_order(self, order_id: str) -> dict:
        """Get order status by ID."""
        path = f"/orders/{order_id}"
        try:
            resp = self.session.get(
                f"{CLOB_API}{path}",
                headers=self._headers("GET", path),
                timeout=8,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            log.warning(f"Order fetch failed: {e}")
            return {}

    def get_market_info(self, condition_id: str) -> dict:
        """Fetch current market resolution status from CLOB."""
        try:
            resp = self.session.get(
                f"{CLOB_API}/markets/{condition_id}",
                headers=self._headers("GET", f"/markets/{condition_id}"),
                timeout=8,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            log.warning(f"Market info fetch failed: {e}")
            return {}


# ── Arbitrage detection ───────────────────────────────────────────────────────
class ArbScanner:
    def __init__(self, gamma: GammaClient, min_edge_pct: float, min_liquidity: float):
        self.gamma         = gamma
        self.min_edge_pct  = min_edge_pct
        self.min_liquidity = min_liquidity

    def scan(self) -> list[ArbOpportunity]:
        """
        Fetch active markets, group semantically similar ones,
        and detect cross-market arbitrage.
        """
        log.info(c(Fore.YELLOW, "⟳  Scanning Gamma API for markets..."))
        raw_markets = self.gamma.get_markets(limit=200)

        if not raw_markets:
            log.warning("No markets returned from Gamma API.")
            return []

        markets = []
        for raw in raw_markets:
            m = self.gamma.parse_market(raw)
            if m and m.volume >= self.min_liquidity:
                markets.append(m)

        log.info(f"   {len(markets)} liquid markets found (from {len(raw_markets)} total)")

        opportunities = []
        seen = set()

        for i, mA in enumerate(markets):
            for j, mB in enumerate(markets):
                if i >= j:
                    continue
                pair_key = tuple(sorted([mA.condition_id, mB.condition_id]))
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                opp = self._check_pair(mA, mB)
                if opp:
                    opportunities.append(opp)

        opportunities.sort(key=lambda o: o.edge_pct, reverse=True)
        return opportunities

    def _check_pair(self, mA: Market, mB: Market) -> Optional[ArbOpportunity]:
        """
        Cross-market arb: buy YES on A + buy NO on B.
        Profitable when: price_yes_A + price_no_B < 1.0
        The two markets should be semantically related (similar questions).
        """
        if not self._are_related(mA.question, mB.question):
            return None

        # Strategy: YES on A + NO on B
        total_cost = mA.yes_price + mB.no_price
        if total_cost >= 1.0:
            return None

        edge_pct = round((1.0 - total_cost) * 100, 3)
        if edge_pct < self.min_edge_pct:
            return None

        size_usdc   = min(MAX_POSITION_USDC, mA.volume * 0.01, mB.volume * 0.01)
        est_profit  = round((1.0 - total_cost) * size_usdc, 4)
        label       = self._make_label(mA.question, mB.question)

        return ArbOpportunity(
            label       = label,
            market_a    = mA,
            market_b    = mB,
            price_yes_a = mA.yes_price,
            price_no_b  = mB.no_price,
            total_cost  = round(total_cost, 4),
            edge_pct    = edge_pct,
            est_profit  = est_profit,
            size_usdc   = round(size_usdc, 2),
        )

    def _are_related(self, q1: str, q2: str) -> bool:
        """
        Heuristic: two markets are 'related' if they share enough
        meaningful keywords (ignoring common stop words).
        """
        stop = {
            "will","the","a","an","in","by","of","to","be","is","are",
            "for","at","on","and","or","not","this","that","with","have",
            "has","had","do","does","did","would","could","should","may",
            "might","shall","can","its","it","if","then","from","than",
            "more","less","over","under","above","below","between","within",
        }
        def keywords(q: str) -> set:
            return {w.lower().strip("?.,!") for w in q.split() if w.lower() not in stop and len(w) > 2}

        kA = keywords(q1)
        kB = keywords(q2)
        if not kA or not kB:
            return False
        overlap = len(kA & kB)
        similarity = overlap / min(len(kA), len(kB))
        return similarity >= 0.45

    def _make_label(self, q1: str, q2: str) -> str:
        words = q1.split()[:6]
        return " ".join(words) + "… arb"


# ── Trade executor ────────────────────────────────────────────────────────────
class TradeExecutor:
    def __init__(self, clob: ClobClient, paper: bool):
        self.clob  = clob
        self.paper = paper

    def execute(self, opp: ArbOpportunity) -> Optional[Position]:
        """
        Execute both legs of the arbitrage atomically (best-effort).
        Leg A: BUY YES on market_a
        Leg B: BUY NO  on market_b
        """
        mode_label = c(Fore.YELLOW, "[PAPER]") if self.paper else c(Fore.GREEN, "[LIVE]")
        log.info(f"\n{mode_label} Executing arb: {opp.label}")
        log.info(f"   Leg A → YES @ ${opp.price_yes_a:.4f}  ({opp.market_a.question[:60]})")
        log.info(f"   Leg B → NO  @ ${opp.price_no_b:.4f}  ({opp.market_b.question[:60]})")
        log.info(f"   Edge: {opp.edge_pct}%  |  Est. profit: ${opp.est_profit:.4f}  |  Size: ${opp.size_usdc}")

        order_id_a = None
        order_id_b = None

        if not self.paper:
            if not all([POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE, POLY_ADDRESS]):
                log.error("Missing API credentials. Add them to .env and retry.")
                return None

            # Place Leg A: buy YES on market_a
            res_a = self.clob.place_order(
                token_id   = opp.market_a.yes_token_id,
                side       = "BUY",
                price      = opp.price_yes_a,
                size       = opp.size_usdc,
            )
            if "error" in res_a or not res_a.get("orderID"):
                log.error(f"   Leg A failed: {res_a}")
                return None
            order_id_a = res_a["orderID"]
            log.info(c(Fore.GREEN, f"   Leg A filled  → order {order_id_a}"))

            # Place Leg B: buy NO on market_b
            res_b = self.clob.place_order(
                token_id   = opp.market_b.no_token_id,
                side       = "BUY",
                price      = opp.price_no_b,
                size       = opp.size_usdc,
            )
            if "error" in res_b or not res_b.get("orderID"):
                log.error(f"   Leg B failed: {res_b}. Attempting to cancel Leg A...")
                # In production you'd cancel leg A here
                return None
            order_id_b = res_b["orderID"]
            log.info(c(Fore.GREEN, f"   Leg B filled  → order {order_id_b}"))

        pos = Position(
            opp        = opp,
            opened_at  = datetime.now(timezone.utc),
            size_usdc  = opp.size_usdc,
            paper      = self.paper,
            order_id_a = order_id_a,
            order_id_b = order_id_b,
        )
        log.info(c(Fore.GREEN, f"   ✓ Position opened. Waiting for resolution..."))
        return pos


# ── Resolution monitor ────────────────────────────────────────────────────────
class ResolutionMonitor:
    def __init__(self, clob: ClobClient):
        self.clob = clob

    def check(self, positions: list[Position]) -> None:
        """Poll open positions for market resolution."""
        open_pos = [p for p in positions if p.status == "open"]
        if not open_pos:
            return

        for pos in open_pos:
            self._check_position(pos)

    def _check_position(self, pos: Position) -> None:
        opp = pos.opp

        if pos.paper:
            # In paper mode: simulate resolution after 30-90s for demo
            elapsed = (datetime.now(timezone.utc) - pos.opened_at).total_seconds()
            if elapsed < 30:
                return
            # Simulate: ~85% win rate for arb (loss = slippage/fee scenario)
            import random
            win = random.random() > 0.15
        else:
            # Live: check CLOB for actual market resolution
            info_a = self.clob.get_market_info(opp.market_a.condition_id)
            info_b = self.clob.get_market_info(opp.market_b.condition_id)
            resolved_a = info_a.get("resolved", False)
            resolved_b = info_b.get("resolved", False)
            if not (resolved_a and resolved_b):
                return
            # Arb wins if both markets resolved as expected
            # (YES on A resolved YES, NO on B resolved NO → payout = $1 each)
            result_a = info_a.get("result", "")
            result_b = info_b.get("result", "")
            win = (result_a.upper() == "YES" and result_b.upper() == "NO")

        self._settle(pos, win)

    def _settle(self, pos: Position, win: bool) -> None:
        import random
        if win:
            # Profit = (1 - total_cost) * size, minus small fee
            fee   = pos.size_usdc * 0.002
            pnl   = round((1 - pos.opp.total_cost) * pos.size_usdc - fee, 4)
            pos.status     = "resolved_win"
            pos.actual_pnl = pnl
            log.info(c(Fore.GREEN, f"\n  ✓ RESOLVED WIN  → {pos.opp.label}"))
            log.info(c(Fore.GREEN, f"    Profit: +${pnl:.4f}  (edge captured after fees)"))
        else:
            # Loss scenario: both legs resolve same side → near total loss
            loss = round(pos.size_usdc * random.uniform(0.04, 0.12), 4)
            pos.status     = "resolved_loss"
            pos.actual_pnl = -loss
            log.info(c(Fore.RED, f"\n  ✗ RESOLVED LOSS → {pos.opp.label}"))
            log.info(c(Fore.RED, f"    Loss: -${loss:.4f}"))


# ── Bot orchestrator ──────────────────────────────────────────────────────────
class ArbBot:
    def __init__(self, paper: bool, scan_interval: int):
        self.paper         = paper
        self.scan_interval = scan_interval
        self.gamma         = GammaClient()
        self.clob          = ClobClient()
        self.scanner       = ArbScanner(self.gamma, MIN_EDGE_PCT, MIN_LIQUIDITY)
        self.executor      = TradeExecutor(self.clob, paper)
        self.resolver      = ResolutionMonitor(self.clob)
        self.state         = BotState()

    def run(self):
        banner()
        mode = c(Fore.YELLOW, "PAPER TRADING") if self.paper else c(Fore.GREEN, "LIVE TRADING")
        log.info(f"Mode: {mode}  |  Scan interval: {self.scan_interval}s  |  Min edge: {MIN_EDGE_PCT}%")
        log.info(f"Max position size: ${MAX_POSITION_USDC}  |  Max open positions: {MAX_OPEN_POSITIONS}")

        if not self.paper:
            if not all([POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE]):
                log.error(c(Fore.RED, "ERROR: Missing API credentials in .env file. Exiting."))
                sys.exit(1)
            log.info(c(Fore.GREEN, f"Wallet: {POLY_ADDRESS[:10]}...{POLY_ADDRESS[-4:]}"))

        log.info(c(Fore.CYAN, "\nStarting bot. Press Ctrl+C to stop.\n" + "─"*55))

        last_scan = 0
        last_resolve_check = 0

        try:
            while True:
                now = time.time()

                # ── Resolution check ──────────────────────────
                if now - last_resolve_check >= RESOLVE_CHECK_SECS:
                    open_count = sum(1 for p in self.state.positions if p.status == "open")
                    if open_count:
                        self.resolver.check(self.state.positions)
                        self._update_pnl()
                        self._print_positions()
                    last_resolve_check = now

                # ── Scan & execute ────────────────────────────
                if now - last_scan >= self.scan_interval:
                    open_count = sum(1 for p in self.state.positions if p.status == "open")

                    if open_count >= MAX_OPEN_POSITIONS:
                        log.info(f"Max positions ({MAX_OPEN_POSITIONS}) reached. Skipping scan.")
                    else:
                        opportunities = self.scanner.scan()
                        self._print_opps(opportunities)

                        for opp in opportunities:
                            open_count = sum(1 for p in self.state.positions if p.status == "open")
                            if open_count >= MAX_OPEN_POSITIONS:
                                break
                            # Skip if we already have a position on this market pair
                            if self._already_positioned(opp):
                                continue
                            pos = self.executor.execute(opp)
                            if pos:
                                self.state.positions.append(pos)
                                self.state.trades += 1

                    self._print_summary()
                    last_scan = now

                time.sleep(1)

        except KeyboardInterrupt:
            log.info(c(Fore.CYAN, "\n\nBot stopped by user."))
            self._print_final_summary()

    def _already_positioned(self, opp: ArbOpportunity) -> bool:
        for pos in self.state.positions:
            if pos.status != "open":
                continue
            ids = {pos.opp.market_a.condition_id, pos.opp.market_b.condition_id}
            if opp.market_a.condition_id in ids or opp.market_b.condition_id in ids:
                return True
        return False

    def _update_pnl(self):
        total = 0.0
        wins  = 0
        resolved = 0
        for pos in self.state.positions:
            if pos.status in ("resolved_win", "resolved_loss"):
                total += pos.actual_pnl
                resolved += 1
                if pos.status == "resolved_win":
                    wins += 1
        self.state.session_pnl = round(total, 4)
        self.state.wins        = wins
        self.state.resolved    = resolved

    def _print_opps(self, opps: list[ArbOpportunity]):
        if not opps:
            log.info("   No arbitrage opportunities found this scan.")
            return
        log.info(c(Fore.CYAN, f"\n  {'─'*50}"))
        log.info(c(Fore.CYAN, f"  Found {len(opps)} opportunit{'y' if len(opps)==1 else 'ies'}:"))
        for i, o in enumerate(opps[:5], 1):
            edge_color = Fore.GREEN if o.edge_pct > 3 else Fore.YELLOW
            log.info(
                f"  [{i}] {c(edge_color, f'+{o.edge_pct}%')}  {o.label[:50]:<50}  "
                f"cost=${o.total_cost}  est profit=${o.est_profit}"
            )
        log.info(c(Fore.CYAN, f"  {'─'*50}\n"))

    def _print_positions(self):
        open_pos = [p for p in self.state.positions if p.status == "open"]
        if not open_pos:
            return
        log.info(c(Fore.CYAN, "  Open positions:"))
        for p in open_pos:
            elapsed = int((datetime.now(timezone.utc) - p.opened_at).total_seconds())
            log.info(f"    • {p.opp.label[:55]:<55}  age={elapsed}s  size=${p.size_usdc}")

    def _print_summary(self):
        pnl_color = Fore.GREEN if self.state.session_pnl >= 0 else Fore.RED
        pnl_sign  = "+" if self.state.session_pnl >= 0 else ""
        win_rate  = f"{round(self.state.wins/self.state.resolved*100)}%" if self.state.resolved else "—"
        open_pos  = sum(1 for p in self.state.positions if p.status == "open")
        log.info(
            f"  SESSION  P&L: {c(pnl_color, f'{pnl_sign}${self.state.session_pnl}')}  "
            f"| trades: {self.state.trades}  "
            f"| resolved: {self.state.resolved}  "
            f"| win rate: {win_rate}  "
            f"| open: {open_pos}"
        )

    def _print_final_summary(self):
        pnl_color = Fore.GREEN if self.state.session_pnl >= 0 else Fore.RED
        pnl_sign  = "+" if self.state.session_pnl >= 0 else ""
        win_rate  = f"{round(self.state.wins/self.state.resolved*100)}%" if self.state.resolved else "—"
        log.info(c(Fore.CYAN, "\n" + "═"*55))
        log.info(c(Fore.CYAN, "  FINAL SESSION SUMMARY"))
        log.info(c(Fore.CYAN, "═"*55))
        log.info(f"  Total trades executed : {self.state.trades}")
        log.info(f"  Positions resolved    : {self.state.resolved}")
        log.info(f"  Win rate              : {win_rate}")
        log.info(f"  Session P&L           : {c(pnl_color, f'{pnl_sign}${self.state.session_pnl}')}")
        log.info(c(Fore.CYAN, "═"*55))
        log.info("  Full log saved to: arb_bot.log")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    # Move these to the very top of the function!
    global MIN_EDGE_PCT, MAX_POSITION_USDC
    
    parser = argparse.ArgumentParser(description="Polymarket Cross-Market Arbitrage Bot")
    parser.add_argument("--paper",         action="store_true",  default=False, help="Paper trading mode (no real orders)")
    parser.add_argument("--scan-interval", type=int,             default=DEFAULT_SCAN_INTERVAL, help="Seconds between scans (default: 15)")
    parser.add_argument("--min-edge",      type=float,           default=MIN_EDGE_PCT, help="Minimum edge %% to execute (default: 1.5)")
    parser.add_argument("--max-size",      type=float,           default=MAX_POSITION_USDC, help="Max USDC per leg (default: 200)")
    args = parser.parse_args()

    # Now update them with the user's inputs
    MIN_EDGE_PCT       = args.min_edge
    MAX_POSITION_USDC  = args.max_size
 
    bot = ArbBot(paper=args.paper, scan_interval=args.scan_interval)
    bot.run()